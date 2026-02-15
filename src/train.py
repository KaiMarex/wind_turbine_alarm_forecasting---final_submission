"""
Training script for LSTM alarm forecasting model.

Pipeline:
1. Load processed data from CSV
2. Create sliding windows (12 timesteps)
3. Split into train/test sets
4. Train LSTM model
5. Save trained model and training history
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from pathlib import Path
import json

import config
from model import create_model


# DATA PREPARATION
# --------------------------------
def create_sliding_windows(df, window_size=config.window_size):
    """
    Create sliding windows from time series data.
    
    For each turbine separately:
    - Take sequences of 'window_size' timesteps
    - Use the label from the LAST timestep as target
    
    Example with window_size=3:
        Input rows:  [0, 1, 2, 3, 4, 5, ...]
        Window 1:    [0, 1, 2] -> label from row 2
        Window 2:    [1, 2, 3] -> label from row 3
        Window 3:    [2, 3, 4] -> label from row 4
    
    Args:
        df: DataFrame with columns [timestamp, turbine_id, features..., alarm_label]
        window_size: Number of timesteps per window (default: 12 from config)
    
    Returns:
        X: Array of shape (num_windows, window_size, num_features)
        y: Array of shape (num_windows,) with binary labels
    """
    feature_cols = [col for col in df.columns 
                    if col not in ['timestamp', 'turbine_id', 'alarm_label']]
    
    X_windows = []
    y_labels = []
    
    # Process each turbine separately (important for time series!)
    for turbine_id in df['turbine_id'].unique():
        turbine_df = df[df['turbine_id'] == turbine_id].sort_values('timestamp')
        
        # Extract features and labels
        features = turbine_df[feature_cols].values  # Shape: (n_rows, n_features)
        labels = turbine_df['alarm_label'].values    # Shape: (n_rows,)
        
        # Create sliding windows
        for i in range(len(features) - window_size + 1):
            # Get window of features
            window = features[i:i + window_size]  # Shape: (window_size, n_features)
            
            # Get label from the LAST timestep of the window
            label = labels[i + window_size - 1]
            
            X_windows.append(window)
            y_labels.append(label)
    
    X = np.array(X_windows, dtype=np.float32)
    y = np.array(y_labels, dtype=np.float32)
    
    print(f"\nSliding Windows Created:")
    print(f"  Total windows: {len(X):,}")
    print(f"  Window shape:  {X.shape}")
    print(f"  Label shape:   {y.shape}")
    print(f"  Alarm ratio:   {y.mean():.1%}")
    
    return X, y


# PYTORCH DATASET
# --------------------------------

class AlarmDataset(Dataset):
    """
    PyTorch Dataset for alarm forecasting.
    
    Wraps numpy arrays into PyTorch tensors and provides indexing.
    """
    
    def __init__(self, X, y):
        """
        Args:
            X: Numpy array of shape (n_samples, window_size, n_features)
            y: Numpy array of shape (n_samples,)
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y).unsqueeze(1)  # Shape: (n_samples, 1)
    
    def __len__(self):
        """Return the number of samples."""
        return len(self.X)
    
    def __getitem__(self, idx):
        """Return one sample (X, y) at index idx."""
        return self.X[idx], self.y[idx]
    

# TRAINING FUNCTION
# --------------------------------
def train_model(model, train_loader, test_loader, num_epochs=config.num_epochs):
    """
    Train the LSTM model.
    
    Args:
        model: AlarmLSTM model instance
        train_loader: DataLoader for training data
        test_loader: DataLoader for test data
        num_epochs: Number of training epochs (default: from config)
    
    Returns:
        history: Dictionary with training metrics per epoch
    """


    criterion = nn.BCELoss(reduction='none')
    
    # Optimiser (Adam)
    optimiser = optim.Adam(model.parameters(), lr=config.learning_rate)
    
    # Track metrics
    history = {
        'train_loss': [],
        'test_loss': [],
        'train_acc': [],
        'test_acc': []
    }
    
    print("\n" + "=" * 70)
    print("TRAINING STARTED")
    print("=" * 70)
    
    for epoch in range(num_epochs):

        # TRAINING PHASE
        #----------------------------------------------------------------------
        model.train()  # Set model to training mode (enables dropout)
        
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_X, batch_y in train_loader:
            # Move data to device
            batch_X = batch_X.to(config.device)
            batch_y = batch_y.to(config.device)
            
            # Zero gradients
            optimiser.zero_grad()
            
            # Forward pass
            outputs = model(batch_X)
            
            # Calculate loss with manual class weighting
            loss_unreduced = criterion(outputs, batch_y)

            # Apply weights: 2.0 for alarms (class 1), 1.0 for normal (class 0)
            weights = batch_y * 4.0 + 1.0  # If label=1: weight=2.0, if label=0: weight=1.0
            loss = (loss_unreduced * weights).mean()
            
            # Backward pass
            loss.backward()

            # Clip gradients to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Update weights
            optimiser.step()
            
            # Track metrics
            train_loss += loss.item() * batch_X.size(0)
            
            # Calculate accuracy (threshold at 0.5)
            predictions = (outputs >= 0.5).float()
            train_correct += (predictions == batch_y).sum().item()
            train_total += batch_y.size(0)
        
        # Average training metrics
        train_loss = train_loss / train_total
        train_acc = train_correct / train_total
        
        # TESTING PHASE
        #----------------------------------------------------------------------
        model.eval()  # Set model to evaluation mode (disables dropout)
        
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():  # Disable gradient calculation (saves memory)
            for batch_X, batch_y in test_loader:
                # Move data to device
                batch_X = batch_X.to(config.device)
                batch_y = batch_y.to(config.device)
                
                # Forward pass
                outputs = model(batch_X)
                
                # Calculate loss
                loss_unreduced = criterion(outputs, batch_y)
                weights = batch_y * 4.0 + 1.0
                loss = (loss_unreduced * weights).mean()

                # Track metrics
                test_loss += loss.item() * batch_X.size(0)
                
                # Calculate accuracy
                predictions = (outputs >= 0.5).float()
                test_correct += (predictions == batch_y).sum().item()
                test_total += batch_y.size(0)
        
        # Average test metrics
        test_loss = test_loss / test_total
        test_acc = test_correct / test_total
        
        # Save metrics
        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        
        # Print progress
        print(f"Epoch [{epoch+1:2d}/{num_epochs}] | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
    
    print("=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)
    
    return history


# SAVE MODEL AND HISTORY
# --------------------------------
def save_model_and_history(model, history):
    """
    Save trained model and training history.
    
    Args:
        model: Trained AlarmLSTM model
        history: Dictionary with training metrics
    """
    # Ensure models directory exists
    config.models_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model weights
    model_path = config.models_dir / "lstm_alarm_model.pth"
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved: {model_path}")
    
    # Save training history as JSON
    history_path = config.models_dir / "training_history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"History saved: {history_path}")
    
    # Print final metrics
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"Final Train Loss:     {history['train_loss'][-1]:.4f}")
    print(f"Final Train Accuracy: {history['train_acc'][-1]:.4f}")
    print(f"Final Test Loss:      {history['test_loss'][-1]:.4f}")
    print(f"Final Test Accuracy:  {history['test_acc'][-1]:.4f}")
    print("=" * 70)


# MAIN EXECUTION
# --------------------------------
def main():
    """Main training pipeline."""
    
    print("\n" + "=" * 70)
    print("WIND TURBINE ALARM FORECASTING - TRAINING")
    print("=" * 70)
    
    # LOAD DATA
    # --------------------------------
    print("\n[1/5] Loading processed data...")
    data_path = config.processed_dir / "poc_data.csv"
    
    if not data_path.exists():
        raise FileNotFoundError(
            f"Processed data not found: {data_path}\n"
            f"Run data_loader.py first to create it."
        )
    
    df = pd.read_csv(data_path)
    print(f"  Loaded {len(df):,} rows from {data_path.name}")
    
    
    # CREATE SLIDING WINDOWS
    # --------------------------------
    print("\n[2/5] Creating sliding windows...")
    X, y = create_sliding_windows(df, window_size=config.window_size)
    
    # TRAIN/TEST SPLIT
    # --------------------------------
    print("\n[3/5] Splitting data...")
    
    # Calculate split index
    split_idx = int(len(X) * config.train_ratio)
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"  Train samples: {len(X_train):,} ({config.train_ratio:.0%})")
    print(f"  Test samples:  {len(X_test):,} ({1-config.train_ratio:.0%})")
    print(f"  Train alarm ratio: {y_train.mean():.1%}")
    print(f"  Test alarm ratio:  {y_test.mean():.1%}")
    
    # Create PyTorch datasets
    train_dataset = AlarmDataset(X_train, y_train)
    test_dataset = AlarmDataset(X_test, y_test)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,  # Shuffle training data
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,  # Don't shuffle test data
        drop_last=False
    )
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Test batches:  {len(test_loader)}")
    
    # CREATE MODEL
    # --------------------------------
    print("\n[4/5] Creating model...")
    model = create_model()
    
    # TRAIN MODEL
    # --------------------------------
    print("\n[5/5] Training model...")
    history = train_model(model, train_loader, test_loader, num_epochs=config.num_epochs)
    
    # SAVE RESULTS
    # --------------------------------
    save_model_and_history(model, history)
    
    print("\n" + "=" * 70)
    print("ALL DONE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
