
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os

# Configuration
DATA_DIR = r"c:\Users\Uday\OneDrive\Documents\shodh\lending_club_project\data"
MODEL_DIR = r"c:\Users\Uday\OneDrive\Documents\shodh\lending_club_project\models"
BATCH_SIZE = 1024
EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class RLDataset(Dataset):
    def __init__(self, csv_path):
        self.data = pd.read_csv(csv_path)
        # We need to reconstruct the reward
        # Reward = (loan_amnt * int_rate / 100) if target=0 (Paid)
        # Reward = -loan_amnt if target=1 (Default)
        # Note: int_rate is usually in percent (e.g., 10.5), so divide by 100.
        
        # Ensure columns exist
        required_cols = ['loan_amnt_orig', 'int_rate_orig', 'target']
        for col in required_cols:
            if col not in self.data.columns:
                raise ValueError(f"Column {col} missing from dataset")
                
        # Drop target and _orig columns from features. 
        # Note: loan_amnt and int_rate (scaled) are still in features, which is good!
        self.features = self.data.drop(columns=['target', 'loan_amnt_orig', 'int_rate_orig']).values.astype(np.float32)
        
        # Calculate rewards
        # We assume all samples in this dataset are Action=1 (Approve)
        loan_amnt = self.data['loan_amnt_orig'].values
        int_rate = self.data['int_rate_orig'].values
        target = self.data['target'].values
        
        self.rewards = np.where(
            target == 0,
            loan_amnt * (int_rate / 100.0),
            -loan_amnt
        ).astype(np.float32)
        
        self.actions = np.ones(len(self.data), dtype=np.int64) # All are approved
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.features[idx], self.actions[idx], self.rewards[idx]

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
        
    def forward(self, x):
        return self.fc(x)

def train_rl_agent():
    print(f"Using device: {DEVICE}")
    
    # Load Data
    print("Loading RL dataset...")
    train_dataset = RLDataset(os.path.join(DATA_DIR, 'train.csv'))
    test_dataset = RLDataset(os.path.join(DATA_DIR, 'test.csv'))
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    input_dim = train_dataset.features.shape[1]
    print(f"Input dimension: {input_dim}")
    
    # Initialize Model
    q_net = QNetwork(input_dim).to(DEVICE)
    optimizer = optim.Adam(q_net.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    
    # Training Loop
    print("Starting RL training...")
    for epoch in range(EPOCHS):
        q_net.train()
        running_loss = 0.0
        for states, actions, rewards in train_loader:
            states, actions, rewards = states.to(DEVICE), actions.to(DEVICE), rewards.to(DEVICE)
            
            # Predict Q values
            q_values = q_net(states)
            
            # We only have data for action=1.
            # Q(s, 1) should match reward.
            # Q(s, 0) should be 0 (Deny = 0 reward).
            
            # Gather Q values for the taken actions (which are all 1)
            # actions is shape [batch], need [batch, 1]
            q_pred = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
            
            # Loss for Action=1
            loss_approve = criterion(q_pred, rewards)
            
            # Loss for Action=0 (Regularization/Constraint)
            # We want Q(s, 0) to be close to 0
            q_deny = q_values[:, 0]
            loss_deny = criterion(q_deny, torch.zeros_like(q_deny))
            
            loss = loss_approve + loss_deny
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {running_loss/len(train_loader):.4f}")
        
    # Evaluation (Estimated Policy Value)
    print("Evaluating Policy Value...")
    q_net.eval()
    total_value = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for states, actions, rewards in test_loader:
            states = states.to(DEVICE)
            rewards = rewards.numpy()
            
            q_values = q_net(states)
            # Policy: argmax Q
            best_actions = torch.argmax(q_values, dim=1).cpu().numpy()
            
            # Calculate value:
            # If policy chooses 1 (Approve), we get the actual reward (since all test samples are approved loans).
            # If policy chooses 0 (Deny), we get 0 reward.
            
            batch_value = np.where(best_actions == 1, rewards, 0.0).sum()
            total_value += batch_value
            total_samples += len(states)
            
    avg_value = total_value / total_samples
    print(f"Average Estimated Policy Value per Loan: ${avg_value:.2f}")
    print(f"Total Estimated Portfolio Value (Test Set): ${total_value:,.2f}")
    
    # Save Model
    model_path = os.path.join(MODEL_DIR, 'rl_model.pth')
    torch.save(q_net.state_dict(), model_path)
    print(f"RL Agent saved to {model_path}")

if __name__ == "__main__":
    train_rl_agent()
