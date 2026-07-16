# 🚗 Safer Autonomous Agents

A risk-aware reinforcement learning framework for autonomous highway driving using **Dueling Deep Q-Networks (Dueling DQN)** and the **highway-fast-v0** environment. The project trains and compares a **Treatment Agent** (risk-aware policy) and a **Control Agent** (baseline policy) under varying traffic conditions, and evaluates their performance using an **Average Treatment Effect (ATE)** inspired analysis.

---

## ✨ Features

- 🧠 Implements a **Dueling Deep Q-Network (Dueling DQN)** with:
  - Experience Replay
  - Target Network Updates
  - Epsilon-Greedy Exploration
- 🚗 Uses the **highway-fast-v0** environment from `highway-env`.
- ⚖️ Trains both **Treatment** and **Control** agents under different traffic settings.
- 📊 Evaluates:
  - Average Reward
  - Success Rate
  - Collision Rate
  - Average Treatment Effect (ATE)
- 💾 Saves trained model checkpoints.
- 📈 Generates performance visualizations for comparison and analysis.

---

## 🛠 Requirements

- Python 3.10+
- NumPy
- PyTorch
- Gymnasium
- highway-env
- Matplotlib

Install the required packages:

```bash
pip install numpy torch gymnasium highway-env matplotlib
```

---

## ▶️ Running the Project

```bash
python safer_autonomous_agents.py
```

The script will:

- Initialize the simulation environment.
- Train both Treatment and Control agents.
- Evaluate their performance.
- Compute Average Treatment Effect (ATE).
- Save trained model checkpoints.
- Generate performance plots and evaluation summaries.

---

# 📸 Sample Outputs

| Environment Initialization | Control Agent | Treatment Agent |
|:--------------------------:|:-------------:|:---------------:|
| <img src="screenshots/env_initialization.png" width="300"> | <img src="screenshots/control_agent.png" width="300"> | <img src="screenshots/treatement_agent.png" width="300"> |
| **Evaluation** | **Summary Output** | **Average Treatment Result** |
| <img src="screenshots/evaluation.png" width="300"> | <img src="screenshots/summary.png" width="300"> | <img src="screenshots/avg_treatment.png" width="300"> |

---

## 📈 Performance Plots

<p align="center">
<img src="screenshots/plots.png" width="900">
</p>

---

## 📚 Methodology

The implementation follows the **Dueling Deep Q-Network (Dueling DQN)** architecture for value-based reinforcement learning. The agent learns separate representations for:

- **State Value Function**
- **Advantage Function**

which are combined to estimate more stable action-value (Q) predictions.

The project compares:

- **Treatment Agent** – Risk-aware policy trained under modified traffic conditions.
- **Control Agent** – Baseline policy trained under standard conditions.

Performance is measured using:

- Average Episode Reward
- Success Rate
- Collision Rate
- Average Treatment Effect (ATE)

---

## 📄 Reference

If you use or extend this project, please cite the original Dueling DQN paper:

> Wang, Z., Schaul, T., Hessel, M., Hasselt, H. V., Lanctot, M., & de Freitas, N. (2016). **Dueling Network Architectures for Deep Reinforcement Learning.** *International Conference on Machine Learning (ICML).*  
> https://arxiv.org/abs/1511.06581

---

## ⭐ Acknowledgements

- OpenAI Gymnasium
- highway-env
- PyTorch
- Dueling DQN (Wang et al., ICML 2016)
