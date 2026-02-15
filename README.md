# Wind Turbine Alarm Forecasting - Proof of Concept

# Overview

This project implements a Proof of Concept (PoC) for Stage 1 of the Alarm Forecasting and Classification (AFC) framework, focusing on binary alarm prediction for wind turbine predictive maintenance.

# PoC Scope:
- Binary alarm forecasting (10-minute window)
- Dataset: 10,000 samples from Hill of Towie Wind Farm
- Model: 2-layer LSTM (52,801 parameters)

# Results:
- Recall: 71.6%
- Precision: 27.5%
- F1-Score: 39.8%
- Status: PoC Successful - I was not expecting fantastic results as we onl used 10,000 samples for the PoC

# Setup Instructions

1. Prerequisites
- Python 3.12.12
- pip (latest version)

2. Create Virtual Environment

macOS/Linux:
python3.12 -m venv .venv
source .venv/bin/activate

Windows:
python -m venv .venv
.venv\Scripts\activate

3. Install Dependencies
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt


# Usage
Load and Verify Data
python -c "import pandas as pd; data = pd.read_csv('data/processed/poc_data.csv'); print(f'Data shape: {data.shape}')"

Expected output: `Data shape: (10000, 13)`

# Load Pre-trained Model
import torch
from src.model import AlarmLSTM

model = AlarmLSTM(input_size=10, hidden_size=64, num_layers=2)
state_dict = torch.load('models/poc/final_model.pth', map_location='cpu', weights_only=False)
model.load_state_dict(state_dict)
print("Model loaded successfully!")

# View Results

Open the Jupyter notebook:
jupyter notebook notebooks/poc_analysis.ipynb

Or run Python analysis (if created):
python src/poc_analysis.py

# Model Architecture
AlarmLSTM(
  (lstm): LSTM(10, 64, num_layers=2, batch_first=True, dropout=0.2)
  (fc): Linear(in_features=64, out_features=1, bias=True)
  (sigmoid): Sigmoid()
)
Total parameters: 52,801


