import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

class StockLSTM(nn.Module):
    def __init__(self, input_size, hidden_layer_size=50, output_size=1):
        super().__init__()
        self.hidden_layer_size = hidden_layer_size
        
        self.lstm1 = nn.LSTM(input_size, hidden_layer_size, batch_first=True)
        self.dropout1 = nn.Dropout(0.2)
        
        self.lstm2 = nn.LSTM(hidden_layer_size, hidden_layer_size, batch_first=True)
        self.dropout2 = nn.Dropout(0.2)
        
        self.linear1 = nn.Linear(hidden_layer_size, 25)
        self.linear2 = nn.Linear(25, output_size)

    def forward(self, input_seq):
        lstm_out, _ = self.lstm1(input_seq)
        lstm_out = self.dropout1(lstm_out)
        
        lstm_out, _ = self.lstm2(lstm_out)
        lstm_out = self.dropout2(lstm_out)
        
        # Take the output of the last time step
        last_time_step = lstm_out[:, -1, :]
        
        out = self.linear1(last_time_step)
        out = self.linear2(out)
        return out

def build_and_train_lstm(X_train, y_train, epochs=20, batch_size=32):
    """
    Builds and trains a multi-layer LSTM model using PyTorch.
    """
    # Convert numpy arrays to PyTorch tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    
    # Create DataLoader
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize the model, loss function, and optimizer
    input_size = X_train.shape[2]
    model = StockLSTM(input_size=input_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Training Loop
    model.train()
    for __ in range(epochs):
        for inputs, targets in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
    return model

def evaluate_lstm(model, X_test, y_test, y_scaler):
    """
    Predicts using the PyTorch LSTM and inverse transforms logic to return metrics.
    """
    model.eval()
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    
    with torch.no_grad():
        predictions = model(X_test_tensor).numpy()
    
    # Inverse transform predictions and true values to get meaningful metrics
    y_test_inv = y_scaler.inverse_transform(y_test)
    preds_inv = y_scaler.inverse_transform(predictions)
    
    mae = mean_absolute_error(y_test_inv, preds_inv)
    rmse = np.sqrt(mean_squared_error(y_test_inv, preds_inv))
    r2 = r2_score(y_test_inv, preds_inv)
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2,
        'Predictions': preds_inv
    }
