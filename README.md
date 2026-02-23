# 📉 Market State Machine: HMM Regime Detection

A stochastic discovery engine that identifies "hidden" market phases using **Gaussian Hidden Markov Models**. This project treats market volatility like a phase transition in physics, identifying latent regimes that aren't visible in raw price action.

## 🚀 The Concept
I built this to experiment with **stochastic modeling**. In physics, we often deal with hidden variables; here, I applied that to finance. The goal was to see if a machine could identify the transition from a "Bull" market to a "Bear" market by analyzing the covariance of returns and intraday range.

## 🛠️ How It Works
* **Stochastic Engine:** Uses `hmmlearn` to fit a 3-component Gaussian HMM.
* **Feature Engineering:** Scales Log Returns and Intraday Volatility to define the state space.
* **Transition Matrix:** Calculates the specific probability of "jumping" between states (e.g., the probability of a sideways market collapsing into a bear regime).
* **3D Visualization:** Generates an interactive Plotly scatter plot mapping Returns vs. Volatility over Time.

## 🧰 Tech Stack
* **Language:** Python 3.x
* **ML/Math:** `hmmlearn`, `scikit-learn`, `NumPy`, `Pandas`
* **Visuals:** `Plotly` (3D Dark Engine)

## 📊 Sample Output
The model outputs a **Transition Matrix** showing the stability of each regime:
- High diagonal values indicate a "stable" regime.
- High off-diagonal values signal an imminent "regime shift."

---
*Built for the fun of deconstructing complex systems.*
