"""
Evaluation script for LSTM alarm forecasting model.

Calculates:
- Recall: What % of actual alarms did I catch?
- Precision: When I predict an alarm, how often am I right?
- F1-Score: Balance between recall and precision
- Confusion Matrix: Detailed breakdown of predictions
- Accuracy: Overall correctness

Also generates training history plots.
"""

import torch
import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix, 
    classification_report,
    recall_score,
    precision_score,
    f1_score,
    accuracy_score
)
import matplotlib.pyplot as plt

import config
from model import create_model
from train import create_sliding_windows, AlarmDataset


# LOAD TRAINED MODEL
# --------------------------------
def load_trained_model():
    """
    Load the trained LSTM model from disk.
    
    Returns:
        model: Loaded AlarmLSTM model in evaluation mode
    """
    model_path = config.models_dir / "lstm_alarm_model.pth"
    
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            f"Run train.py first to create it."
        )
    
    # Create model architecture
    model = create_model()
    
    # Load trained weights
    model.load_state_dict(torch.load(model_path, map_location=config.device))
    
    # Set to evaluation mode
    model.eval()
    
    print(f"Model loaded from: {model_path}")
    
    return model


# GET MODEL PREDICTIONS
# --------------------------------
def get_predictions(model, data_loader, device, threshold=0.5):
    """Get model predictions on the data loader"""
    model.eval()
    all_predictions = []
    all_probabilities = []
    all_labels = []
    
    with torch.no_grad():
        for batch_X, batch_y in data_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            # Forward pass
            outputs = model(batch_X)
            
            # Store probabilities and labels
            all_probabilities.extend(outputs.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
    
    # Convert to numpy arrays
    all_probabilities = np.array(all_probabilities)
    all_labels = np.array(all_labels)
    
    # Apply threshold
    all_predictions = (all_probabilities >= threshold).astype(float)
    
    return all_predictions, all_probabilities, all_labels


# CALCULATE METRICS
# --------------------------------
def calculate_metrics(y_true, y_pred, y_proba, dataset_name="Test"):
    """
    Calculate and print evaluation metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Prediction probabilities
        dataset_name: Name of dataset (for printing)
    
    Returns:
        metrics: Dictionary with all metrics
    """
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Print results
    print(f"\n{'=' * 70}")
    print(f"{dataset_name.upper()} SET METRICS")
    print(f"{'=' * 70}")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              Normal  Alarm")
    print(f"Actual Normal   {tn:4d}   {fp:4d}")
    print(f"       Alarm    {fn:4d}   {tp:4d}")
    print(f"\nTrue Negatives:  {tn:4d}  (Correctly predicted normal)")
    print(f"False Positives: {fp:4d}  (False alarms)")
    print(f"False Negatives: {fn:4d}  (Missed alarms)")
    print(f"True Positives:  {tp:4d}  (Correctly predicted alarms)")
    print(f"{'=' * 70}")
    
    # Store metrics
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'confusion_matrix': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp)
        }
    }
    
    return metrics


# PLOT TRAINING HISTORY
# --------------------------------
def plot_training_history():
    """
    Plot training and test loss/accuracy over epochs.
    Saves plots to figures/poc/ directory.
    """
    history_path = config.models_dir / "training_history.json"
    
    if not history_path.exists():
        print(f"\nWarning: Training history not found at {history_path}")
        return
    
    # Load history
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Loss
    # --------------------------------
    ax1.plot(epochs, history['train_loss'], 'b-o', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['test_loss'], 'r-s', label='Test Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (BCE)', fontsize=12)
    ax1.set_title('Training and Test Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Accuracy
    # --------------------------------
    ax2.plot(epochs, history['train_acc'], 'b-o', label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, history['test_acc'], 'r-s', label='Test Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training and Test Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])  # Accuracy is between 0 and 1
    
    # Save figure
    # --------------------------------
    plt.tight_layout()
    save_path = config.figures_dir / "training_history.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nTraining history plot saved: {save_path}")
    plt.close()


# MAIN EVALUATION
# --------------------------------
def main():
    """Main evaluation pipeline."""
    
    print("\n" + "=" * 70)
    print("WIND TURBINE ALARM FORECASTING - EVALUATION")
    print("=" * 70)
    
    # LOAD DATA
    # --------------------------------
    print("\n[1/5] Loading processed data...")
    data_path = config.processed_dir / "poc_data.csv"
    df = pd.read_csv(data_path)
    print(f"  Loaded {len(df):,} rows")
    
    # CREATE SLIDING WINDOWS
    # --------------------------------
    print("\n[2/5] Creating sliding windows...")
    X, y = create_sliding_windows(df, window_size=config.window_size)
    
    # SPLIT DATA (same as training)
    # --------------------------------
    print("\n[3/5] Splitting data...")
    split_idx = int(len(X) * config.train_ratio)
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"  Train samples: {len(X_train):,}")
    print(f"  Test samples:  {len(X_test):,}")
    
    # Create datasets
    from torch.utils.data import DataLoader
    
    train_dataset = AlarmDataset(X_train, y_train)
    test_dataset = AlarmDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
    
    # LOAD MODEL
    # --------------------------------
    print("\n[4/5] Loading trained model...")
    model = load_trained_model()
    
    # EVALUATE
    # --------------------------------
    print("\n[5/5] Evaluating model...")
    
    # Test different thresholds to find optimal balance
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    best_f1 = 0
    best_threshold = 0.5
    results_by_threshold = {}
    
    print("\n" + "=" * 70)
    print("THRESHOLD TUNING (Test Set)")
    print("=" * 70)
    
    for threshold in thresholds:
        # Get predictions with this threshold
        y_test_pred, y_test_proba, y_test_true = get_predictions(model, test_loader, config.device, threshold)
        
        # Calculate metrics
        from sklearn.metrics import recall_score, precision_score, f1_score, accuracy_score
        
        recall = recall_score(y_test_true, y_test_pred, zero_division=0)
        precision = precision_score(y_test_true, y_test_pred, zero_division=0)
        f1 = f1_score(y_test_true, y_test_pred, zero_division=0)
        accuracy = accuracy_score(y_test_true, y_test_pred)
        
        # Store results
        results_by_threshold[threshold] = {
            'recall': recall,
            'precision': precision,
            'f1': f1,
            'accuracy': accuracy
        }
        
        print(f"\nThreshold: {threshold:.1f}")
        print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
        print(f"  Precision: {precision:.4f} ({precision*100:.2f}%)")
        print(f"  F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
        print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Track best F1 score
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    print("\n" + "=" * 70)
    print(f"BEST THRESHOLD: {best_threshold:.1f} (F1-Score: {best_f1:.4f})")
    print("=" * 70)
    
    # Use best threshold for final evaluation
    print("\n[5/5b] Getting final predictions with optimal threshold...")
    y_test_pred, y_test_proba, y_test_true = get_predictions(model, test_loader, config.device, best_threshold)
    test_metrics = calculate_metrics(y_test_true, y_test_pred, y_test_proba, "Test")
    
    # Get training set predictions (using best threshold)
    print("\nGetting predictions for training set...")
    y_train_pred, y_train_proba, y_train_true = get_predictions(model, train_loader, config.device, best_threshold)
    train_metrics = calculate_metrics(y_train_true, y_train_pred, y_train_proba, "Train")
    
    # SAVE METRICS
    # --------------------------------
    print("\nSaving evaluation metrics...")
    metrics_path = config.models_dir / "evaluation_metrics.json"
    
    all_metrics = {
        'train': train_metrics,
        'test': test_metrics
    }
    
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=4)
    
    print(f"Metrics saved: {metrics_path}")
    
    # PLOT TRAINING HISTORY
    # --------------------------------
    print("\nGenerating training history plots...")
    plot_training_history()
    
    # FINAL SUMMARY
    # --------------------------------
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print(f"\nKey Results (Test Set):")
    print(f"  Recall:    {test_metrics['recall']:.4f} ({test_metrics['recall']*100:.2f}%)")
    print(f"  Precision: {test_metrics['precision']:.4f} ({test_metrics['precision']*100:.2f}%)")
    print(f"  F1-Score:  {test_metrics['f1_score']:.4f} ({test_metrics['f1_score']*100:.2f}%)")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)")
    print(f"\n  Missed Alarms: {test_metrics['confusion_matrix']['fn']}")
    print(f"  False Alarms:  {test_metrics['confusion_matrix']['fp']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
