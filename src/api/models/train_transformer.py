import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import os
import joblib
try:
    from .preprocessing import NeuroTracePreprocessor
except ImportError:
    from preprocessing import NeuroTracePreprocessor

# --- Model Definition ---
class NeuroTraceTransformer(nn.Module):
    def __init__(self, input_dim_seq, input_dim_static, hidden_dim, num_layers, num_heads, output_dim, dropout=0.1):
        super(NeuroTraceTransformer, self).__init__()
        
        # Temporal Branch
        self.embedding = nn.Linear(input_dim_seq, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Static Branch
        self.static_fc = nn.Sequential(
            nn.Linear(input_dim_static, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Fusion
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + (hidden_dim // 2), hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid()
        )
        
    def forward(self, x_seq, x_static):
        # x_seq: [batch, seq_len, input_dim_seq]
        # x_static: [batch, input_dim_static]
        
        # Temporal processing
        h_seq = self.embedding(x_seq)
        h_seq = self.transformer_encoder(h_seq)
        h_seq_pool = torch.mean(h_seq, dim=1) # Global Average Pooling
        
        # Static processing
        h_static = self.static_fc(x_static)
        
        # Concatenate
        combined = torch.cat((h_seq_pool, h_static), dim=1)
        
        return self.classifier(combined)

# --- Dataset ---
class NeuroDataset(Dataset):
    def __init__(self, X_seq, X_static, y):
        self.X_seq = torch.FloatTensor(X_seq)
        self.X_static = torch.FloatTensor(X_static)
        self.y = torch.FloatTensor(y)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X_seq[idx], self.X_static[idx], self.y[idx]

# --- Training Loop ---
def train_transformer():
    print("Loading data for Transformer...")
    static = pd.read_csv('data/patients.csv')
    temporal = pd.read_csv('data/temporal.csv')
    
    proc = NeuroTracePreprocessor()
    proc.load_scalers() # Use scalers fitted from baseline step or fit again if needed
    # Ideally should fit on training set only, but consistent with baseline approach here
    proc.fit(static, temporal)
    
    X_seq, X_static, y = proc.transform_transformer(static, temporal)
    
    # Split
    X_seq_train, X_seq_test, X_static_train, X_static_test, y_train, y_test = train_test_split(
        X_seq, X_static, y, test_size=0.2, random_state=42
    )
    
    train_dataset = NeuroDataset(X_seq_train, X_static_train, y_train)
    test_dataset = NeuroDataset(X_seq_test, X_static_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Hyperparameters
    input_dim_seq = X_seq.shape[2]
    input_dim_static = X_static.shape[1]
    hidden_dim = 64
    num_layers = 2
    num_heads = 4
    output_dim = 1
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on {device}...")
    
    model = NeuroTraceTransformer(input_dim_seq, input_dim_static, hidden_dim, num_layers, num_heads, output_dim).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 20
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_seq, batch_static, batch_y in train_loader:
            batch_seq, batch_static, batch_y = batch_seq.to(device), batch_static.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_seq, batch_static).squeeze()
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")
            
    # Evaluation
    model.eval()
    y_preds = []
    y_true = []
    with torch.no_grad():
        for batch_seq, batch_static, batch_y in test_loader:
            batch_seq, batch_static = batch_seq.to(device), batch_static.to(device)
            outputs = model(batch_seq, batch_static).squeeze()
            y_preds.extend(outputs.cpu().numpy())
            y_true.extend(batch_y.numpy())
            
    y_preds = np.array(y_preds)
    y_true = np.array(y_true)
    y_pred_cls = (y_preds > 0.5).astype(int)
    
    acc = accuracy_score(y_true, y_pred_cls)
    auc = roc_auc_score(y_true, y_preds)
    
    print(f"\nTransformer Model Performance:")
    print(f"Accuracy: {acc:.4f}")
    print(f"AUC: {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred_cls))
    
    # Save Model
    os.makedirs('models_saved', exist_ok=True)
    torch.save(model.state_dict(), 'models_saved/transformer_model.pth')
    print("Model saved to models_saved/transformer_model.pth")

if __name__ == "__main__":
    train_transformer()
