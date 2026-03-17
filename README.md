# 🚀 ACER (Actor-Critic with Experience Replay)

CartPole 환경에서 **ACER 알고리즘을 직접 구현**한 프로젝트입니다.

> Actor-Critic의 안정성과 DQN의 샘플 효율성을 결합한 강화학습 알고리즘

---

## 🔗 Notion 정리

👉 https://www.notion.so/ACER-326441f66d7880c0adb2d9df9f76d013?source=copy_link
(과제 상세 정리 및 이론 설명)

---

## 📌 Overview

ACER는 다음 두 가지를 결합합니다:

* Actor-Critic (A2C / A3C 계열)
* Experience Replay (DQN 계열)

👉 즉,

**On-policy 안정성 + Off-policy 효율성**

---

## 🧠 Key Ideas

### 1. Importance Sampling

ρ = π(a|s) / μ(a|s)

* 과거 데이터(μ)를 현재 정책(π)에 맞게 보정

---

### 2. Truncation

ρ → min(c, ρ)

* Variance explosion 방지

---

### 3. Bias Correction

* 잘린 부분을 보정하여 unbiased 유지

---

### 4. Retrace

* 안정적인 Q-value 추정
* Off-policy에서도 학습 가능

---

## ⚙️ Implementation

### ✔️ 주요 구성

* Actor-Critic Network
* Replay Buffer
* On-policy + Off-policy 혼합 학습
* Multiprocessing 환경

👉 코드: `ACER_test.py`

---

## 🔁 Training Flow

1. Trajectory 수집 (On-policy)
2. Replay Buffer 저장
3. On-policy 업데이트
4. Off-policy Replay 업데이트

---

## 📊 Results (CartPole-v1)
```
Step # : 4000, avg score : 220.6
Step # : 8000, avg score : 243.9
Step # : 12000, avg score : 225.3
Step # : 16000, avg score : 462.1
Step # : 20000, avg score : 404.5
Step # : 24000, avg score : 500.0
Step # : 28000, avg score : 395.1
Step # : 32000, avg score : 500.0
Step # : 36000, avg score : 500.0
Step # : 40000, avg score : 500.0
```
---

## 📈 Analysis

* 최대 점수: 500
* 대부분 구간에서 500 도달

👉 **Solved (문제 해결 성공)**

### 특징

* 빠른 수렴
* 안정적인 학습
* Replay 사용에도 divergence 없음

---

## 🆚 Comparison

A2C

* 안정적
* 데이터 재사용 불가

A3C

* 병렬 학습
* On-policy

ACER

* Replay + Off-policy
* 구현 복잡

---

## 🧩 Why ACER?

* A3C → 데이터 낭비
* DQN → Actor 없음

👉 ACER:

**데이터를 버리지 않는 Actor-Critic**

---

## 🛠️ Requirements

pip install gymnasium torch numpy

---

## ▶️ Run

python ACER_test.py

---

## 💡 Summary

ACER는 Actor-Critic 기반 알고리즘에 Replay Buffer를 결합하여
**샘플 효율성과 학습 안정성을 동시에 달성한 알고리즘이다.**
