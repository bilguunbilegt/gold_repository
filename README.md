# Gold Price Prediction using Deep Learning

Neural time-series modeling of gold futures prices using LSTM and Feedforward architectures.

## Project Overview

This research investigates how sequence-based neural architectures learn and represent temporal dependencies in noisy commodity price data, specifically gold futures. The project implements both LSTM networks (with explicit temporal memory) and feedforward neural networks (baseline without temporal memory) to compare their performance on gold price prediction.

## Research Question

*"How do sequence-based neural architectures learn and represent temporal dependencies in noisy commodity price data?"*

## Project Structure

```
code/
├── src/
│   ├── data_preprocessing.py    # Data loading, windowing, and preprocessing
│   ├── models.py               # LSTM and Feedforward model architectures
│   └── evaluation.py           # Comprehensive evaluation and visualization
├── tests/                      # Unit tests (to be implemented)
├── main.py                     # Main execution script
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── data/                       # Data files (features_full.csv, etc.)
```

## Data

The project uses the `features_full.csv` file which contains:
- **Target variables**: `close`, `ds`, `y`
- **Technical indicators**: Multiple lag features (`lag_1`, `lag_2`, `lag_3`, `lag_5`, `lag_10`, `lag_21`)
- **Rolling averages**: `rolling_mean_7`, `rolling_mean_21`, `rolling_mean_63`
- **Date range**: 2016 to present (daily gold futures data)

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

Run the complete experiment with default parameters:
```bash
python main.py
```

### Advanced Usage

Customize the experiment with command-line arguments:
```bash
python main.py --window_size 30 --epochs 150 --batch_size 64 --lstm_hidden 128
```

### Available Arguments

- `--window_size`: Time series window size (default: 30)
- `--epochs`: Number of training epochs (default: 100)
- `--batch_size`: Batch size for training (default: 32)
- `--lstm_hidden`: LSTM hidden layer size (default: 64)
- `--ff_hidden`: Feedforward hidden layer sizes (default: [128, 64, 32])
- `--data_path`: Path to data file (default: features_full.csv)
- `--results_dir`: Directory to save results (default: ./results)

## Models

### 1. Feedforward Baseline
- Multi-layer perceptron without explicit temporal memory
- Input: Flattened time series window
- Architecture: [128, 64, 32] hidden layers with ReLU activation
- Purpose: Baseline comparison without temporal modeling

### 2. LSTM Model
- Long Short-Term Memory network with explicit temporal memory
- Input: Sequential time series window
- Architecture: 2-layer LSTM with 64 hidden units
- Purpose: Primary model for temporal dependency learning

## Evaluation

The framework provides comprehensive evaluation including:

### Performance Metrics
- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error

### Visualizations
- Training/validation loss curves
- Actual vs predicted scatter plots
- Time series comparison plots
- Residual analysis
- Metrics comparison charts

### Stability Analysis
- Rolling window error analysis
- Error volatility measurement
- Temporal stability assessment

## Results

After running the experiment, results are saved to the specified `results_dir`:
- `metrics_table.csv`: Performance comparison table
- `predictions_comparison.csv`: Raw predictions for further analysis
- `training_history.png`: Training curves
- `predictions.png`: Actual vs predicted plots
- `time_series.png`: Time series comparison
- `residuals.png`: Residual analysis
- `metrics_comparison.png`: Metrics bar charts

## Research Focus

This project emphasizes:
1. **Architectural Behavior**: How different neural architectures handle temporal dependencies
2. **Training Stability**: Sensitivity to hyperparameters and training dynamics
3. **Representation Learning**: How models learn temporal patterns in noisy financial data
4. **Comparative Analysis**: LSTM vs feedforward performance on commodity price prediction

## Dependencies

- PyTorch: Deep learning framework
- NumPy: Numerical computing
- Pandas: Data manipulation
- Scikit-learn: Machine learning utilities
- Matplotlib/Seaborn: Data visualization

## Author

Bilguun Byambadorj  
AI / Deep Learning Researcher  
Northwestern University - MSDS 458 Deep Learning

## License

This project is part of academic research on neural time-series modeling for financial forecasting.
