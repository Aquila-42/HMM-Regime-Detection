pip install hmmlearn yfinance pandas numpy scikit-learn plotly

 pip install --upgrade pip

import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM
import warnings

# Suppress deprecation warnings for a cleaner output
warnings.filterwarnings("ignore")

class AdvancedRegimeModel:
    def __init__(self, ticker="SPY"):
        self.ticker = ticker
        # 3 components represent: Bull, Bear, and Sideways
        self.model = GaussianHMM(n_components=3, covariance_type="full", n_iter=1000, random_state=42)
        self.data = None

    def fetch_and_prep(self):
        print(f"--- Downloading data for {self.ticker} ---")
        df = yf.download(self.ticker, period='5y', interval='1d')
        
        # Physics-inspired feature engineering
        # We use Log Returns for better statistical properties in HMM
        df['Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        df['Range'] = (df['High'] - df['Low']) / df['Close'] # Intraday Volatility
        
        self.data = df.dropna()
        return self.data

    def fit_regimes(self):
        print("--- Fitting Hidden Markov Model ---")
        # Selecting features for the "Hidden" state detection
        X = self.data[['Returns', 'Range']].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        self.model.fit(X_scaled)
        regimes = self.model.predict(X_scaled)
        
        # Map regimes based on mean returns so 0, 1, 2 are consistent across runs
        state_means = []
        for i in range(self.model.n_components):
            state_means.append(self.data.iloc[regimes == i]['Returns'].mean())
        
        # Order: Bear (lowest returns) -> Sideways -> Bull (highest returns)
        ordered_states = np.argsort(state_means)
        state_map = {ordered_states[0]: 'Bear', ordered_states[1]: 'Sideways', ordered_states[2]: 'Bull'}
        
        self.data['Regime_ID'] = regimes
        self.data['Regime_Name'] = self.data['Regime_ID'].map(state_map)
        return self.data

    def visualize(self):
        print("--- Generating 3D Visualization ---")
        fig = go.Figure()

        # Color mapping for clarity
        colors = {'Bear': 'red', 'Sideways': 'blue', 'Bull': 'green'}
        
        for name, color in colors.items():
            cluster = self.data[self.data['Regime_Name'] == name]
            fig.add_trace(go.Scatter3d(
                x=cluster['Returns'],
                y=cluster['Range'],
                z=np.arange(len(cluster)), # Time axis
                mode='markers',
                marker=dict(size=4, color=color, opacity=0.7),
                name=name
            ))

        fig.update_layout(
            title=f"3D Market Regime State Machine: {self.ticker} (2021-2026)",
            scene=dict(
                xaxis_title='Log Returns',
                yaxis_title='Intraday Range (Vol)',
                zaxis_title='Time (Days)',
                bgcolor="black"
            ),
            template="plotly_dark",
            margin=dict(l=0, r=0, b=0, t=40)
        )
        fig.show()

# --- Execution Block ---
if __name__ == "__main__":
    # Initialize the project
    project = AdvancedRegimeModel("SPY")
    
    # 1. Get Data
    project.fetch_and_prep()
    
    # 2. Train HMM and Predict States
    project.fit_regimes()
    
    # 3. Print the Transition Matrix (The "State Machine" probabilities)
    print("\nState Transition Matrix (Probability of jumping from state A to B):")
    print(project.model.transmat_.round(3))
    
    # 4. Launch 3D Visualizer
    project.visualize()
