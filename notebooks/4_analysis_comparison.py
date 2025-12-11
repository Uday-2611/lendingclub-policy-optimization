
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configuration
DATA_DIR = r"c:\Users\Uday\OneDrive\Documents\shodh\lending_club_project\data"
MODEL_DIR = r"c:\Users\Uday\OneDrive\Documents\shodh\lending_club_project\models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Re-define models (should be imported but for standalone script we redefine or import)
# For simplicity in this script, I'll redefine the classes to avoid import issues if paths are tricky
class MLP(nn.Module):
    def __init__(self, input_dim):
        super(MLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    def forward(self, x): return self.layers(x)

class QNetwork(nn.Module):
    def __init__(self, input_dim, action_dim=2):
        super(QNetwork, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, action_dim)
        )
    def forward(self, x): return self.fc(x)

def load_data():
    print("Loading test data...")
    df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
    
    # Features for DL (all except target and _orig)
    # Features for RL (all except target and _orig) - same as DL features in this setup
    
    drop_cols = ['target', 'loan_amnt_orig', 'int_rate_orig']
    dl_features = df.drop(columns=[c for c in drop_cols if c in df.columns]).values.astype(np.float32)
    rl_features = dl_features # Same features
    
    targets = df['target'].values
    loan_amnt = df['loan_amnt_orig'].values
    int_rate = df['int_rate_orig'].values
    
    return df, dl_features, rl_features, targets, loan_amnt, int_rate

def analyze():
    df, dl_features, rl_features, targets, loan_amnt, int_rate = load_data()
    
    input_dim_dl = dl_features.shape[1]
    input_dim_rl = rl_features.shape[1]
    
    # Load DL Model
    print("Loading DL Model...")
    dl_model = MLP(input_dim_dl).to(DEVICE)
    dl_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'dl_model.pth')))
    dl_model.eval()
    
    # Load RL Model
    print("Loading RL Model...")
    rl_model = QNetwork(input_dim_rl).to(DEVICE)
    rl_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'rl_model.pth')))
    rl_model.eval()
    
    # Predict
    print("Running predictions...")
    with torch.no_grad():
        # DL Predictions (Prob of Default)
        dl_preds = dl_model(torch.tensor(dl_features).to(DEVICE)).cpu().numpy().flatten()
        
        # RL Predictions (Q-values)
        q_values = rl_model(torch.tensor(rl_features).to(DEVICE)).cpu().numpy()
        # RL Policy: Approve if Q(s, 1) > Q(s, 0) (or > 0 if we enforced 0)
        # Let's use argmax
        rl_actions = np.argmax(q_values, axis=1)
        
    # Define DL Policy: Deny if Prob Default > Threshold
    # Threshold usually 0.5, but for financial safety maybe lower? Let's use 0.5 for now.
    dl_actions = (dl_preds < 0.5).astype(int) # 1 if Safe (Paid), 0 if Default
    # Wait, dl_preds is Prob(Default). So if pred < 0.5, we predict Paid (0).
    # If we predict Paid, we Approve (1).
    # If we predict Default, we Deny (0).
    
    # Comparison
    df['dl_prob_default'] = dl_preds
    df['dl_action'] = dl_actions
    df['rl_q0'] = q_values[:, 0]
    df['rl_q1'] = q_values[:, 1]
    df['rl_action'] = rl_actions
    
    # Metrics
    print("\n--- Comparison ---")
    agreement = (df['dl_action'] == df['rl_action']).mean()
    print(f"Policy Agreement: {agreement:.2%}")
    
    print("\nConfusion Matrix (DL vs RL):")
    print(pd.crosstab(df['dl_action'], df['rl_action'], rownames=['DL Action'], colnames=['RL Action']))
    
    # Financial Analysis
    # Actual Outcome (if Approved)
    # If target=0 (Paid): Profit = loan_amnt * int_rate/100
    # If target=1 (Default): Loss = -loan_amnt
    
    actual_rewards = np.where(targets == 0, loan_amnt * (int_rate/100.0), -loan_amnt)
    
    # Portfolio Value
    dl_value = np.sum(np.where(df['dl_action'] == 1, actual_rewards, 0))
    rl_value = np.sum(np.where(df['rl_action'] == 1, actual_rewards, 0))
    max_possible_value = np.sum(np.where(actual_rewards > 0, actual_rewards, 0)) # Oracle
    
    print(f"\n--- Financial Impact (Test Set) ---")
    print(f"DL Policy Value: ${dl_value:,.2f}")
    print(f"RL Policy Value: ${rl_value:,.2f}")
    print(f"Max Possible Value (Oracle): ${max_possible_value:,.2f}")
    
    # Divergence Analysis
    print("\n--- Divergence Analysis ---")
    # Use _orig columns for display
    df['loan_amnt_orig'] = loan_amnt
    df['int_rate_orig'] = int_rate
    
    # Case 1: DL Denies (High Risk), RL Approves
    mask1 = (df['dl_action'] == 0) & (df['rl_action'] == 1)
    if mask1.sum() > 0:
        print(f"\nDL Deny / RL Approve: {mask1.sum()} cases")
        subset = df[mask1]
        print(subset[['loan_amnt_orig', 'int_rate_orig', 'dl_prob_default', 'rl_q1', 'target']].head())
        print(f"Avg Int Rate: {subset['int_rate_orig'].mean():.2f}% vs Global: {df['int_rate_orig'].mean():.2f}%")
        print(f"Avg DL Prob Default: {subset['dl_prob_default'].mean():.2f}")
    
    # Case 2: DL Approves (Low Risk), RL Denies
    mask2 = (df['dl_action'] == 1) & (df['rl_action'] == 0)
    if mask2.sum() > 0:
        print(f"\nDL Approve / RL Deny: {mask2.sum()} cases")
        subset = df[mask2]
        print(subset[['loan_amnt_orig', 'int_rate_orig', 'dl_prob_default', 'rl_q1', 'target']].head())
        print(f"Avg Int Rate: {subset['int_rate_orig'].mean():.2f}%")
        print(f"Avg DL Prob Default: {subset['dl_prob_default'].mean():.2f}")

    # Save results to file
    with open('results.txt', 'w') as f:
        f.write(f"Policy Agreement: {agreement:.2%}\n")
        f.write(f"DL Policy Value: ${dl_value:,.2f}\n")
        f.write(f"RL Policy Value: ${rl_value:,.2f}\n")
        f.write(f"Max Possible Value: ${max_possible_value:,.2f}\n")
        f.write(f"DL Deny/RL Approve Cases: {mask1.sum()}\n")
        f.write(f"DL Approve/RL Deny Cases: {mask2.sum()}\n")

if __name__ == "__main__":
    analyze()
