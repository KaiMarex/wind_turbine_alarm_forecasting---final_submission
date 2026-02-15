"""
Configuration file for Wind Turbine Alarm Forecasting PoC.
Stores all hyperparameters and paths in one place.
"""

from pathlib import Path
import torch

# FILE PATHS
#--------------------------------
# Get project root directory (go up from src/config.py to project root)
project_root = Path(__file__).parent.parent.parent

# Define directory structure
data_dir = project_root / "data"
raw_dir = data_dir / "raw"
processed_dir = data_dir / "processed" 
models_dir = project_root / "models" / "poc"
figures_dir = project_root / "figures" / "poc"  # <- ADD THIS LINE

# Create directories if they don't exist
processed_dir.mkdir(parents=True, exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)
figures_dir.mkdir(parents=True, exist_ok=True)  # <- ADD THIS LINE

print(f"Config loaded. Project root: {project_root}")

#DATA CONFIGURATION
#--------------------------------
#Sample size for PoC (paper used ~300,000 samples)
sample_size = 10000

# Sliding window parameters (from Shah & Tan 2025 paper)
window_size = 12       # 12 timesteps = 12 x 10min = 2 hours of history
forecast_steps = 1     # Predict 1 step ahead = 10 minutes

# Number of features (paper used 136, I am using 10 most important)
num_features = 10

# Train/test split
train_ratio = 0.7      # 70% training, 30% testing

# MODEL ARCHIUTECTURE
#--------------------------------
# LSTM configuration (simplified from paper's 6-layer design)
hidden_size = 64       # Number of memory units in each LSTM layer
num_layers = 2         # Number of stacked LSTM layers
dropout = 0.2          # Dropout rate to prevent overfitting

# Note: Paper uses 6 layers (512-256-128-64-32-16)
# PoC uses 2 layers (64-32) to prove concept faster

#TRAINING CONFIGURATION
#--------------------------------
batch_size = 32        # Process 32 samples at once
learning_rate = 0.001  # Step size for gradient descent (Adam optimiser)
num_epochs = 10        # Number of complete passes through training data

# Reproducibility
random_seed = 42       # Fixed seed for consistent results

# COMPUTE DEVICE
#--------------------------------
if torch.backends.mps.is_available():
    device = torch.device("mps")  # Apple Silicon GPU
    print("Using Apple Silicon GPU (MPS)")
elif torch.cuda.is_available():
    device = torch.device("cuda")  # NVIDIA GPU
    print("Using NVIDIA GPU (CUDA)")
else:
    device = torch.device("cpu")  # CPU fallback
    print("Using CPU (will be slower)")

#TESTING CONFIG FILE
#--------------------------------
if __name__ == "__main__":
    print("\n" + "="*60)
    print("WIND TURBINE ALARM FORECASTING - PoC CONFIGURATION")
    print("="*60)
    print(f"Data:       {sample_size:,} samples")
    print(f"Window:     {window_size} timesteps ({window_size * 10} minutes)")
    print(f"Forecast:   {forecast_steps} step ({forecast_steps * 10} minutes)")
    print(f"Features:   {num_features} (vs. 136 in paper)")
    print(f"Model:      {num_layers}-layer LSTM ({hidden_size} units)")
    print(f"Training:   {num_epochs} epochs, batch size {batch_size}")
    print(f"Device:     {device}")
    print(f"Paths:")
    print(f"  Models:   {models_dir}")
    print(f"  Figures:  {figures_dir}")
    print("="*60)

# to test the config, run:
# python src/poc/config.py