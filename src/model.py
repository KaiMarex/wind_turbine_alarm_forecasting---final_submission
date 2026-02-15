"""
LSTM Model for Wind Turbine Alarm Forecasting.

Architecture:
- Input: (batch_size, window_size=12, num_features=10)
- LSTM Layer 1: 64 units with dropout
- LSTM Layer 2: 32 units with dropout
- Dense Layer: 1 unit with sigmoid activation
- Output: Binary prediction (0 or 1)
"""

import torch
import torch.nn as nn

import config


# LSTM MODEL CLASS
#--------------------------------
class AlarmLSTM(nn.Module):
    """
    LSTM model for binary alarm prediction.
    
    Args:
        input_size: Number of input features (default: from config)
        hidden_size: Number of LSTM units (default: from config)
        num_layers: Number of LSTM layers (default: from config)
        dropout: Dropout rate (default: from config)
    """
    
    def __init__(self, 
                 input_size=config.num_features,
                 hidden_size=config.hidden_size,
                 num_layers=config.num_layers,
                 dropout=config.dropout):
        super(AlarmLSTM, self).__init__()
        
        # Store configuration
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,      # 10 features
            hidden_size=hidden_size,    # 64 units
            num_layers=num_layers,      # 2 layers
            dropout=dropout,             # 0.2 dropout
            batch_first=True            # Input shape: (batch, seq, features)
        )
        
        # Output layer (binary classification)
        self.fc = nn.Linear(hidden_size, 1)

        #Sigmoid activation for binary output
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, window_size, num_features)
               Example: (32, 12, 10)
        
        Returns:
            Output tensor of shape (batch_size, 1) with values between 0 and 1
        """
        # Pass through LSTM layers
        # lstm_out shape: (batch_size, window_size, hidden_size)
        # h_n shape: (num_layers, batch_size, hidden_size)
        # c_n shape: (num_layers, batch_size, hidden_size)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Take the output from the last time step
        # Shape: (batch_size, hidden_size)
        last_output = lstm_out[:, -1, :]
        
        # Pass through fully connected layer
        # Shape: (batch_size, 1)
        output = self.fc(last_output)
        
        # Apply sigmoid to get probability
        output = self.sigmoid(output)

        return output
    

# MODEL CREATION HELPER
#--------------------------------
def create_model():
    """
    Create and return an AlarmLSTM model instance.
    Uses configuration from config.py.
    
    Returns:
        AlarmLSTM model moved to the configured device (CPU/GPU)
    """
    model = AlarmLSTM(
        input_size=config.num_features,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout
    )
    
    # Move model to device (MPS/CUDA/CPU)
    model = model.to(config.device)
    
    # Print model summary
    print("\nModel Architecture:")
    print("=" * 60)
    print(f"Input size:    {config.num_features} features")
    print(f"Hidden size:   {config.hidden_size} units")
    print(f"Num layers:    {config.num_layers}")
    print(f"Dropout:       {config.dropout}")
    print(f"Device:        {config.device}")
    print("=" * 60)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters:      {total_params:,}")
    print(f"Trainable parameters:  {trainable_params:,}")
    print("=" * 60)
    
    return model   


# TEST (when running this file directly)
#--------------------------------
if __name__ == "__main__":
    print("\nTesting LSTM Model...")
    
    # Create model
    model = create_model()
    
    # Create dummy input (batch_size=4, window_size=12, num_features=10)
    dummy_input = torch.randn(4, config.window_size, config.num_features)
    dummy_input = dummy_input.to(config.device)
    
    print(f"\nTest input shape:  {dummy_input.shape}")
    
    # Forward pass
    output = model(dummy_input)
    
    print(f"Test output shape: {output.shape}")
    print(f"Output values:     {output.squeeze().detach().cpu().numpy()}")
    print("\nModel test successful!") 

# To test the model, run:
# python src/model.py
