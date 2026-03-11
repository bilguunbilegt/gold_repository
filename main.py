#!/usr/bin/env python3
"""
Gold Price Prediction using Deep Learning
Main execution script for training and evaluating LSTM and Feedforward models

Author: Bilguun Byambadorj
Project: Neural Time-Series Modeling of Gold Futures Prices
"""

import os
import sys
import argparse
import warnings
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import pandas as pd
from data_preprocessing import GoldPriceDataPreprocessor
from models import FeedforwardBaseline, LSTMModel, ModelTrainer, calculate_metrics
from evaluation import ModelEvaluator, analyze_model_stability

warnings.filterwarnings('ignore')

def main():
    parser = argparse.ArgumentParser(description='Gold Price Prediction with Deep Learning')
    parser.add_argument('--window_size', type=int, default=30, 
                       help='Window size for time series (default: 30)')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs (default: 100)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training (default: 32)')
    parser.add_argument('--lstm_hidden', type=int, default=64,
                       help='LSTM hidden size (default: 64)')
    parser.add_argument('--ff_hidden', type=int, nargs='+', default=[128, 64, 32],
                       help='Feedforward hidden layer sizes (default: [128, 64, 32])')
    parser.add_argument('--data_path', type=str, default='features_full.csv',
                       help='Path to data file (default: features_full.csv)')
    parser.add_argument('--results_dir', type=str, default='./results',
                       help='Directory to save results (default: ./results)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("GOLD PRICE PREDICTION - DEEP LEARNING EXPERIMENTS")
    print("=" * 60)
    print(f"Window Size: {args.window_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"LSTM Hidden Size: {args.lstm_hidden}")
    print(f"Feedforward Hidden Layers: {args.ff_hidden}")
    print(f"Data File: {args.data_path}")
    print("=" * 60)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    try:
        # 1. Data Preprocessing
        print("\n1. LOADING AND PREPROCESSING DATA")
        print("-" * 40)
        
        preprocessor = GoldPriceDataPreprocessor(window_size=args.window_size)
        
        # Check if data file exists
        if not os.path.exists(args.data_path):
            raise FileNotFoundError(f"Data file not found: {args.data_path}")
        
        # Load and prepare data
        df = preprocessor.load_data(args.data_path)
        print(f"✓ Data loaded: {df.shape}")
        print(f"✓ Date range: {df['Date'].min()} to {df['Date'].max()}")
        
        X, y = preprocessor.prepare_features(df)
        print(f"✓ Features prepared: {X.shape}")
        print(f"✓ Targets prepared: {y.shape}")
        
        # Temporal train/test split
        X_train, X_test, y_train, y_test = preprocessor.temporal_train_test_split(X, y, test_size=0.2)
        
        # Further split training into train/validation for early stopping
        val_split_idx = int(len(X_train) * 0.8)
        X_val = X_train[val_split_idx:]
        y_val = y_train[val_split_idx:]
        X_train = X_train[:val_split_idx]
        y_train = y_train[:val_split_idx]
        
        print(f"✓ Train set: {X_train.shape}")
        print(f"✓ Validation set: {X_val.shape}")
        print(f"✓ Test set: {X_test.shape}")
        
        # 2. Feedforward Baseline Model
        print("\n2. TRAINING FEEDFORWARD BASELINE MODEL")
        print("-" * 45)
        
        # Calculate input size for feedforward (flattened window)
        input_size_ff = X_train.shape[1] * X_train.shape[2]
        
        ff_model = FeedforwardBaseline(input_size=input_size_ff, hidden_sizes=args.ff_hidden)
        ff_trainer = ModelTrainer(ff_model, learning_rate=0.001)
        
        print(f"✓ Feedforward model initialized: {sum(p.numel() for p in ff_model.parameters())} parameters")
        
        ff_history = ff_trainer.train(
            X_train, y_train, X_val, y_val,
            epochs=args.epochs, batch_size=args.batch_size, patience=15
        )
        
        # Evaluate feedforward model
        ff_pred = ff_trainer.predict(X_test)
        ff_metrics = calculate_metrics(y_test, ff_pred)
        
        print(f"✓ Feedforward training completed")
        print(f"✓ Test RMSE: {ff_metrics['RMSE']:.4f}")
        print(f"✓ Test MAE: {ff_metrics['MAE']:.4f}")
        
        # Store results
        evaluator.add_model_results(
            'Feedforward Baseline', y_test, ff_pred, ff_metrics, ff_history
        )
        
        # 3. LSTM Model
        print("\n3. TRAINING LSTM MODEL")
        print("-" * 25)
        
        lstm_model = LSTMModel(
            input_size=X_train.shape[2], 
            hidden_size=args.lstm_hidden,
            num_layers=2,
            dropout=0.2
        )
        lstm_trainer = ModelTrainer(lstm_model, learning_rate=0.001)
        
        print(f"✓ LSTM model initialized: {sum(p.numel() for p in lstm_model.parameters())} parameters")
        
        lstm_history = lstm_trainer.train(
            X_train, y_train, X_val, y_val,
            epochs=args.epochs, batch_size=args.batch_size, patience=15
        )
        
        # Evaluate LSTM model
        lstm_pred = lstm_trainer.predict(X_test)
        lstm_metrics = calculate_metrics(y_test, lstm_pred)
        
        print(f"✓ LSTM training completed")
        print(f"✓ Test RMSE: {lstm_metrics['RMSE']:.4f}")
        print(f"✓ Test MAE: {lstm_metrics['MAE']:.4f}")
        
        # Store results
        evaluator.add_model_results(
            'LSTM', y_test, lstm_pred, lstm_metrics, lstm_history
        )
        
        # 4. Model Comparison and Analysis
        print("\n4. MODEL COMPARISON AND ANALYSIS")
        print("-" * 35)
        
        # Stability analysis
        ff_stability = analyze_model_stability(y_test, ff_pred)
        lstm_stability = analyze_model_stability(y_test, lstm_pred)
        
        print(f"Feedforward Error Volatility: {ff_stability['error_volatility']:.4f}")
        print(f"LSTM Error Volatility: {lstm_stability['error_volatility']:.4f}")
        
        # Generate comprehensive report
        print("\n5. GENERATING COMPREHENSIVE REPORT")
        print("-" * 38)
        
        # Create results directory
        Path(args.results_dir).mkdir(exist_ok=True)
        
        # Generate report and visualizations
        metrics_df = evaluator.generate_comprehensive_report(args.results_dir)
        
        # Save predictions for further analysis
        results_df = pd.DataFrame({
            'Actual': y_test,
            'Feedforward_Prediction': ff_pred,
            'LSTM_Prediction': lstm_pred
        })
        results_df.to_csv(f"{args.results_dir}/predictions_comparison.csv", index=False)
        
        print(f"\n✓ All results saved to: {args.results_dir}")
        print("=" * 60)
        print("EXPERIMENT COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
        return metrics_df
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    results = main()
