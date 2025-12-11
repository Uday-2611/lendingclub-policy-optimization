
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
import os

# Configuration
DATA_DIR = r"c:\Users\Uday\OneDrive\Documents\shodh\lending_club_project\data"
MODEL_DIR = r"c:\Users\Uday\OneDrive\Documents\shodh\lending_club_project\models"
os.makedirs(MODEL_DIR, exist_ok=True)

BATCH_SIZE = 1024
EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class LoanDataset(Dataset):
    def __init__(self, csv_path):
        self.data = pd.read_csv(csv_path)
        # Drop target and _orig columns
        drop_cols = ['target', 'loan_amnt_orig', 'int_rate_orig']
        self.features = self.data.drop(columns=[c for c in drop_cols if c in self.data.columns]).values.astype(np.float32)
        self.labels = self.data['target'].values.astype(np.float32)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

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
        
    def forward(self, x):
        return self.layers(x)

def train_model():
    print(f"Using device: {DEVICE}")
    
    # Load Data
    print("Loading datasets...")
    train_dataset = LoanDataset(os.path.join(DATA_DIR, 'train.csv'))
    test_dataset = LoanDataset(os.path.join(DATA_DIR, 'test.csv'))
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    input_dim = train_dataset.features.shape[1]
    print(f"Input dimension: {input_dim}")
    
    # Initialize Model
    model = MLP(input_dim).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training Loop
    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE).unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {running_loss/len(train_loader):.4f}")
        
    # Evaluation
    print("Evaluating...")
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            all_preds.extend(outputs.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    all_preds = np.array(all_preds).flatten()
    all_labels = np.array(all_labels).flatten()
    
    auc = roc_auc_score(all_labels, all_preds)
    # Threshold for F1
    preds_binary = (all_preds > 0.5).astype(int)
    f1 = f1_score(all_labels, preds_binary)
    acc = accuracy_score(all_labels, preds_binary)
    
    print(f"\nTest Results:")
    print(f"AUC: {auc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Accuracy: {acc:.4f}")
    
    # Save Model
    model_path = os.path.join(MODEL_DIR, 'dl_model.pth')
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_model()
