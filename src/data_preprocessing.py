import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')

class GoldPriceDataPreprocessor:
    """
    Data preprocessing pipeline for gold price prediction using features_full.csv
    Implements windowing, normalization, and train/test splits for time series data
    """
    
    def __init__(self, window_size: int = 30):
        """
        Initialize the preprocessor
        
        Args:
            window_size: Number of previous days to use for prediction
        """
        self.window_size = window_size
        self.scaler = MinMaxScaler()
        self.feature_columns = None
        self.target_column = 'close'
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load and clean the gold price data"""
        df = pd.read_csv(file_path)
        
        # Convert date column and sort
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
        
        # Remove any rows with missing values
        df = df.dropna()
        
        return df
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare features and targets for time series modeling
        
        Args:
            df: Input dataframe with features
            
        Returns:
            X: Feature sequences of shape (n_samples, window_size, n_features)
            y: Target values of shape (n_samples,)
        """
        # Select feature columns (exclude Date and target)
        exclude_cols = ['Date', 'ds', 'y', self.target_column]
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        self.feature_columns = feature_cols
        
        # Extract features and target
        features = df[feature_cols].values
        targets = df[self.target_column].values
        
        # Normalize features
        features_scaled = self.scaler.fit_transform(features)
        
        # Create sliding windows
        X, y = self._create_sliding_windows(features_scaled, targets)
        
        return X, y
    
    def _create_sliding_windows(self, features: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sliding windows for time series data
        
        Args:
            features: Normalized feature array
            targets: Target values
            
        Returns:
            X: Windowed features
            y: Corresponding targets (next day's close price)
        """
        X, y = [], []
        
        for i in range(len(features) - self.window_size):
            # Window of features
            X.append(features[i:i + self.window_size])
            # Target is the next day's close price
            y.append(targets[i + self.window_size])
        
        return np.array(X), np.array(y)
    
    def temporal_train_test_split(self, X: np.ndarray, y: np.ndarray, 
                                 test_size: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Create temporally ordered train/test split to avoid look-ahead bias
        
        Args:
            X: Feature sequences
            y: Target values
            test_size: Proportion of data for testing
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        split_idx = int(len(X) * (1 - test_size))
        
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        return X_train, X_test, y_train, y_test
    
    def get_data_info(self, df: pd.DataFrame) -> dict:
        """Get basic information about the dataset"""
        return {
            'shape': df.shape,
            'date_range': (df['Date'].min(), df['Date'].max()),
            'columns': list(df.columns),
            'missing_values': df.isnull().sum().sum(),
            'feature_columns': self.feature_columns if self.feature_columns else 'Not set yet'
        }

def main():
    """Example usage of the data preprocessor"""
    preprocessor = GoldPriceDataPreprocessor(window_size=30)
    
    # Load data
    df = preprocessor.load_data('../features_full.csv')
    print("Data Info:", preprocessor.get_data_info(df))
    
    # Prepare features
    X, y = preprocessor.prepare_features(df)
    print(f"Features shape: {X.shape}")
    print(f"Targets shape: {y.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.temporal_train_test_split(X, y)
    print(f"Train shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")

if __name__ == "__main__":
    main()
