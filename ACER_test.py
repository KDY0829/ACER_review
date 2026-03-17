import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import torch.multiprocessing as mp
import numpy as np
import random
from collections import deque

# Hyperparameters
n_train_processes = 4
learning_rate = 0.0005
update_interval = 8
gamma = 0.99
max_train_steps = 50000
PRINT_INTERVAL = 500

# ACER 전용 하이퍼파라미터
replay_ratio = 4          # on-policy update 1번마다 off-policy replay 몇 번 할지
replay_start_size = 50    # 버퍼에 trajectory가 이 개수 이상 쌓이면 replay 시작
buffer_capacity = 2000
c_trunc = 10.0            # truncated importance sampling 계수
entropy_coef = 0.01
value_coef = 0.5
max_grad_norm = 5.0
eps = 1e-8


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 256)
        self.fc_pi = nn.Linear(256, 2)
        self.fc_q = nn.Linear(256, 2)

    def _forward_body(self, x):
        x = F.relu(self.fc1(x))
        return x

    def pi(self, x, softmax_dim=1):
        x = self._forward_body(x)
        logits = self.fc_pi(x)
        prob = F.softmax(logits, dim=softmax_dim)
        return prob

    def q(self, x):
        x = self._forward_body(x)
        q = self.fc_q(x)
        return q

    def v(self, x):
        prob = self.pi(x, softmax_dim=1)
        q = self.q(x)
        v = (prob * q).sum(dim=1, keepdim=True)
        return v


def worker(worker_id, master_end, worker_end):
    master_end.close()
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=worker_id)

    while True:
        cmd, data = worker_end.recv()

        if cmd == "step":
            obs, reward, terminated, truncated, info = env.step(int(data))
            done = terminated or truncated

            if done:
                obs, _ = env.reset()

            worker_end.send((obs, reward, done, info))

        elif cmd == "reset":
            obs, _ = env.reset()
            worker_end.send(obs)

        elif cmd == "close":
            env.close()
            worker_end.close()
            break

        elif cmd == "get_spaces":
            worker_end.send((env.observation_space, env.action_space))

        else:
            raise NotImplementedError(f"Unknown command: {cmd}")


class ParallelEnv:
    def __init__(self, n_envs):
        self.nenvs = n_envs
        self.waiting = False
        self.closed = False
        self.workers = []

        master_ends, worker_ends = zip(*[mp.Pipe() for _ in range(self.nenvs)])
        self.master_ends = master_ends
        self.worker_ends = worker_ends

        for worker_id, (master_end, worker_end) in enumerate(zip(master_ends, worker_ends)):
            p = mp.Process(target=worker, args=(worker_id, master_end, worker_end))
            p.daemon = True
            p.start()
            self.workers.append(p)

        for worker_end in worker_ends:
            worker_end.close()

    def step_async(self, actions):
        for master_end, action in zip(self.master_ends, actions):
            master_end.send(("step", int(action)))
        self.waiting = True

    def step_wait(self):
        results = [master_end.recv() for master_end in self.master_ends]
        self.waiting = False
        obs, rews, dones, infos = zip(*results)
        return (
            np.stack(obs).astype(np.float32),
            np.array(rews, dtype=np.float32),
            np.array(dones, dtype=np.bool_),
            infos,
        )

    def step(self, actions):
        self.step_async(actions)
        return self.step_wait()

    def reset(self):
        for master_end in self.master_ends:
            master_end.send(("reset", None))
        return np.stack([master_end.recv() for master_end in self.master_ends]).astype(np.float32)

    def close(self):
        if self.closed:
            return

        if self.waiting:
            _ = [master_end.recv() for master_end in self.master_ends]

        for master_end in self.master_ends:
            master_end.send(("close", None))

        for worker in self.workers:
            worker.join()

        self.closed = True


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def put(self, trajectory):
        self.buffer.append(trajectory)

    def sample(self):
        return random.choice(self.buffer)

    def size(self):
        return len(self.buffer)


@torch.no_grad()
def collect_trajectory(envs, model, s):
    s_lst, a_lst, r_lst, mask_lst, mu_lst = [], [], [], [], []

    for _ in range(update_interval):
        s_tensor = torch.from_numpy(s).float()
        prob = model.pi(s_tensor, softmax_dim=1)

        a = Categorical(prob).sample()
        s_prime, r, done, info = envs.step(a.cpu().numpy())

        s_lst.append(s.copy())
        a_lst.append(a.cpu().numpy().copy())
        r_lst.append((r / 100.0).copy())
        mask_lst.append((1.0 - done.astype(np.float32)).copy())
        mu_lst.append(prob.cpu().numpy().copy())

        s = s_prime

    trajectory = {
        "states": np.array(s_lst, dtype=np.float32),        # [T, N, 4]
        "actions": np.array(a_lst, dtype=np.int64),         # [T, N]
        "rewards": np.array(r_lst, dtype=np.float32),       # [T, N]
        "masks": np.array(mask_lst, dtype=np.float32),      # [T, N]
        "behavior_probs": np.array(mu_lst, dtype=np.float32),  # [T, N, A]
        "last_state": s.copy().astype(np.float32),          # [N, 4]
    }
    return trajectory, s


def split_trajectory_by_env(trajectory):
    traj_list = []
    T, N, _ = trajectory["states"].shape

    for env_idx in range(N):
        traj = {
            "states": trajectory["states"][:, env_idx, :].copy(),            # [T, 4]
            "actions": trajectory["actions"][:, env_idx].copy(),             # [T]
            "rewards": trajectory["rewards"][:, env_idx].copy(),             # [T]
            "masks": trajectory["masks"][:, env_idx].copy(),                 # [T]
            "behavior_probs": trajectory["behavior_probs"][:, env_idx, :].copy(),  # [T, A]
            "last_state": trajectory["last_state"][env_idx].copy(),          # [4]
        }
        traj_list.append(traj)

    return traj_list


def acer_update(model, optimizer, trajectory, on_policy=True):
    states = torch.tensor(trajectory["states"], dtype=torch.float32)          # [T, 4]
    actions = torch.tensor(trajectory["actions"], dtype=torch.long).unsqueeze(1)  # [T, 1]
    rewards = torch.tensor(trajectory["rewards"], dtype=torch.float32)        # [T]
    masks = torch.tensor(trajectory["masks"], dtype=torch.float32)            # [T]
    behavior_probs = torch.tensor(trajectory["behavior_probs"], dtype=torch.float32)  # [T, A]
    last_state = torch.tensor(trajectory["last_state"], dtype=torch.float32).unsqueeze(0)  # [1, 4]

    pi = model.pi(states, softmax_dim=1)         # [T, A]
    q = model.q(states)                          # [T, A]
    v = (pi * q).sum(dim=1)                      # [T]
    q_a = q.gather(1, actions).squeeze(1)        # [T]
    pi_a = pi.gather(1, actions).squeeze(1)      # [T]
    mu_a = behavior_probs.gather(1, actions).squeeze(1)  # [T]

    with torch.no_grad():
        q_ret = model.v(last_state).squeeze(0).squeeze(0)  # scalar

    actor_losses = []
    correction_losses = []
    critic_losses = []
    entropy_losses = []

    for t in reversed(range(states.size(0))):
        q_ret = rewards[t] + gamma * q_ret * masks[t]

        rho = pi[t] / (behavior_probs[t] + eps)     # [A]
        rho_a = pi_a[t] / (mu_a[t] + eps)           # scalar
        rho_bar = torch.clamp(rho_a, max=c_trunc)

        advantage = q_ret - v[t]

        # truncated importance sampling actor loss
        actor_loss = -rho_bar.detach() * torch.log(pi_a[t] + eps) * advantage.detach()

        # bias correction term
        correction_coeff = torch.clamp(1.0 - c_trunc / (rho + eps), min=0.0)
        correction_adv = (q[t] - v[t]).detach()
        correction_loss = -torch.sum(
            correction_coeff.detach() * pi[t] * torch.log(pi[t] + eps) * correction_adv
        )

        critic_loss = 0.5 * (q_ret.detach() - q_a[t]) ** 2
        entropy_loss = -torch.sum(pi[t] * torch.log(pi[t] + eps))

        actor_losses.append(actor_loss)
        correction_losses.append(correction_loss)
        critic_losses.append(critic_loss)
        entropy_losses.append(entropy_loss)

        with torch.no_grad():
            retrace_coeff = torch.clamp(rho_a, max=1.0)
            q_ret = retrace_coeff * (q_ret - q_a[t]) + v[t]

    actor_loss = torch.stack(actor_losses).mean()
    correction_loss = torch.stack(correction_losses).mean()
    critic_loss = torch.stack(critic_losses).mean()
    entropy_bonus = torch.stack(entropy_losses).mean()

    loss = actor_loss + correction_loss + value_coef * critic_loss - entropy_coef * entropy_bonus

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()

    return {
        "loss": loss.item(),
        "actor_loss": actor_loss.item(),
        "correction_loss": correction_loss.item(),
        "critic_loss": critic_loss.item(),
        "entropy": entropy_bonus.item(),
    }


def test(step_idx, model):
    env = gym.make("CartPole-v1")
    score = 0.0
    num_test = 10

    for _ in range(num_test):
        s, _ = env.reset()
        done = False

        while not done:
            with torch.no_grad():
                prob = model.pi(torch.from_numpy(s).float().unsqueeze(0), softmax_dim=1)
            a = prob.argmax(dim=1).item()

            s_prime, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated

            s = s_prime
            score += r

    print(f"Step # : {step_idx}, avg score : {score / num_test:.1f}")
    env.close()


def main():
    envs = ParallelEnv(n_train_processes)

    model = ActorCritic()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    replay_buffer = ReplayBuffer(buffer_capacity)

    step_idx = 0
    s = envs.reset()

    while step_idx < max_train_steps:
        # 1) on-policy trajectory 수집
        trajectory, s = collect_trajectory(envs, model, s)
        step_idx += update_interval * n_train_processes

        # 2) env별 trajectory로 분리해서 replay buffer에 저장
        traj_list = split_trajectory_by_env(trajectory)
        for traj in traj_list:
            replay_buffer.put(traj)

        # 3) on-policy update
        for traj in traj_list:
            acer_update(model, optimizer, traj, on_policy=True)

        # 4) off-policy replay update
        if replay_buffer.size() >= replay_start_size:
            n_replay_updates = replay_ratio * len(traj_list)
            for _ in range(n_replay_updates):
                replay_traj = replay_buffer.sample()
                acer_update(model, optimizer, replay_traj, on_policy=False)

        if step_idx % PRINT_INTERVAL == 0:
            test(step_idx, model)

    envs.close()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()