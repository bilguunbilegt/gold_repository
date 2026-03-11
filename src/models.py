import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple
import numpy as np

class FeedforwardBaseline(nn.Module):
    """
    Feedforward neural network baseline without explicit temporal memory
    Uses flattened window as input features
    """
    
    def __init__(self, input_size: int, hidden_sizes: list = [128, 64, 32]):
        """
        Initialize feedforward network
        
        Args:
            input_size: Flattened input size (window_size * n_features)
            hidden_sizes: List of hidden layer sizes
        """
        super(FeedforwardBaseline, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_size = hidden_size
        
        # Output layer for regression
        layers.append(nn.Linear(prev_size, 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, window_size, n_features)
            
        Returns:
            Output tensor of shape (batch_size, 1)
        """
        # Flatten the sequence dimension
        batch_size = x.size(0)
        x_flat = x.view(batch_size, -1)
        return self.network(x_flat)

class LSTMModel(nn.Module):
    """
    LSTM network for time series prediction with explicit temporal memory
    """
    
    def __init__(self, input_size: int, hidden_size: int = 64, 
                 num_layers: int = 2, dropout: float = 0.2):
        """
        Initialize LSTM model
        
        Args:
            input_size: Number of features per time step
            hidden_size: LSTM hidden state size
            num_layers: Number of LSTM layers
            dropout: Dropout rate between LSTM layers
        """
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Fully connected layers for prediction
        self.fc_layers = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
            Output tensor of shape (batch_size, 1)
        """
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use the last hidden state for prediction
        last_hidden = hidden[-1]  # Take last layer's hidden state
        
        # Pass through fully connected layers
        output = self.fc_layers(last_hidden)
        
        return output

class ModelTrainer:
    """
    Training and evaluation framework for neural network models
    """
    
    def __init__(self, model: nn.Module, learning_rate: float = 0.001):
        """
        Initialize trainer
        
        Args:
            model: Neural network model to train
            learning_rate: Learning rate for optimization
        """
        self.model = model
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
    
    def prepare_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert numpy arrays to PyTorch tensors"""
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.FloatTensor(y).to(self.device)
        return X_tensor, y_tensor
    
    def train_epoch(self, X_train: torch.Tensor, y_train: torch.Tensor, 
                   batch_size: int = 32) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        n_batches = 0
        
        # Mini-batch training
        for i in range(0, len(X_train), batch_size):
            batch_X = X_train[i:i+batch_size]
            batch_y = y_train[i:i+batch_size]
            
            self.optimizer.zero_grad()
            outputs = self.model(batch_X)
            loss = self.criterion(outputs.squeeze(), batch_y)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        return total_loss / n_batches
    
    def evaluate(self, X_val: torch.Tensor, y_val: torch.Tensor) -> float:
        """Evaluate model on validation data"""
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_val)
            loss = self.criterion(outputs.squeeze(), y_val)
        return loss.item()
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 100, batch_size: int = 32,
              patience: int = 10) -> dict:
        """
        Train the model with early stopping
        
        Returns:
            Dictionary with training history
        """
        X_train_tensor, y_train_tensor = self.prepare_data(X_train, y_train)
        X_val_tensor, y_val_tensor = self.prepare_data(X_val, y_val)
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training
            train_loss = self.train_epoch(X_train_tensor, y_train_tensor, batch_size)
            val_loss = self.evaluate(X_val_tensor, y_val_tensor)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # Load best model
        self.model.load_state_dict(torch.load('best_model.pth'))
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': best_val_loss
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions on new data"""
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor)
        
        return predictions.cpu().numpy().squeeze()

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate regression metrics"""
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape
    }
