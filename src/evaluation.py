import os
import warnings
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")


class ModelEvaluator:
    """
    Comprehensive evaluation and journal-style visualization for
    gold price prediction models.
    """

    def __init__(self):
        self.results = {}

    def add_model_results(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        metrics: dict,
        training_history: Optional[dict] = None,
    ):
        """
        Store results for a model.

        Args:
            model_name: Name of the model.
            y_true: True values.
            y_pred: Predicted values.
            metrics: Dictionary of performance metrics.
            training_history: Training/validation loss history.
        """
        self.results[model_name] = {
            "y_true": np.asarray(y_true),
            "y_pred": np.asarray(y_pred),
            "metrics": metrics,
            "training_history": training_history,
        }

    @staticmethod
    def _plain_number_formatter(x, pos):
        """Format axis ticks without scientific notation."""
        return f"{x:,.0f}"

    def create_metrics_table(self) -> pd.DataFrame:
        """
        Create a comparison table of metrics.

        Returns:
            DataFrame containing model metrics.
        """
        metrics_data = []

        for model_name, results in self.results.items():
            metrics = results["metrics"]
            row = {"Model": model_name}
            row.update(metrics)
            metrics_data.append(row)

        df = pd.DataFrame(metrics_data)

        preferred_order = ["Model", "MSE", "RMSE", "MAE", "MAPE"]
        existing_cols = [col for col in preferred_order if col in df.columns]
        remaining_cols = [col for col in df.columns if col not in existing_cols]
        df = df[existing_cols + remaining_cols]

        return df.round(2)

    def save_metrics_table(self, save_path: str):
        """
        Save the metrics table to CSV.

        Args:
            save_path: File path for CSV output.
        """
        df = self.create_metrics_table()
        df.to_csv(save_path, index=False)

    def plot_metrics_comparison(self, save_path: Optional[str] = None):
        """
        Plot journal-style comparison of RMSE and MAE only.
        """
        df = self.create_metrics_table()

        required_cols = ["RMSE", "MAE"]
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            print(f"Skipping metrics comparison plot. Missing columns: {missing}")
            return

        x = np.arange(len(df))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10, 6))

        rmse_bars = ax.bar(x - width / 2, df["RMSE"], width, label="RMSE")
        mae_bars = ax.bar(x + width / 2, df["MAE"], width, label="MAE")

        ax.set_title(
            "Prediction Error Comparison for Gold Price Forecasting Models",
            fontsize=13,
        )
        ax.set_xlabel("Model", fontsize=11)
        ax.set_ylabel("Error (USD)", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(df["Model"], rotation=0)
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.3)

        ax.yaxis.set_major_formatter(FuncFormatter(self._plain_number_formatter))

        ax.bar_label(rmse_bars, fmt="%.2f", padding=3, fontsize=9)
        ax.bar_label(mae_bars, fmt="%.2f", padding=3, fontsize=9)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    def plot_training_history(self, save_path: Optional[str] = None):
        """
        Plot training and validation loss curves with improved journal-style labeling.
        """
        valid_models = [
            (model_name, results)
            for model_name, results in self.results.items()
            if results["training_history"] is not None
        ]

        if not valid_models:
            print("No training history available to plot.")
            return

        fig, axes = plt.subplots(
            len(valid_models), 1, figsize=(10, 4.8 * len(valid_models)), squeeze=False
        )
        axes = axes.flatten()

        for idx, (model_name, results) in enumerate(valid_models):
            history = results["training_history"]

            train_losses = history.get("train_losses", [])
            val_losses = history.get("val_losses", [])

            axes[idx].plot(train_losses, linewidth=2, label="Training Loss")
            axes[idx].plot(val_losses, linewidth=2, label="Validation Loss")
            axes[idx].set_title(
                f"Training Loss Convergence for {model_name}",
                fontsize=12,
            )
            axes[idx].set_xlabel("Epoch", fontsize=11)
            axes[idx].set_ylabel("Loss (MSE)", fontsize=11)
            axes[idx].legend(frameon=False)
            axes[idx].grid(True, alpha=0.3)
            axes[idx].yaxis.set_major_formatter(
                FuncFormatter(self._plain_number_formatter)
            )

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    def plot_predictions_scatter(self, save_path: Optional[str] = None):
        """
        Plot actual vs predicted scatter. Useful as a diagnostic figure.
        """
        n_models = len(self.results)
        if n_models == 0:
            print("No model results available to plot.")
            return

        fig, axes = plt.subplots(
            n_models, 1, figsize=(8, 5 * n_models), squeeze=False
        )
        axes = axes.flatten()

        for idx, (model_name, results) in enumerate(self.results.items()):
            y_true = results["y_true"]
            y_pred = results["y_pred"]

            axes[idx].scatter(y_true, y_pred, alpha=0.5, s=18)
            min_val = min(y_true.min(), y_pred.min())
            max_val = max(y_true.max(), y_pred.max())
            axes[idx].plot(
                [min_val, max_val],
                [min_val, max_val],
                linestyle="--",
                linewidth=1.5,
                label="Perfect Prediction",
            )

            axes[idx].set_title(
                f"Actual vs Predicted Gold Price ({model_name})",
                fontsize=12,
            )
            axes[idx].set_xlabel("Actual Gold Price (USD)", fontsize=11)
            axes[idx].set_ylabel("Predicted Gold Price (USD)", fontsize=11)
            axes[idx].legend(frameon=False)
            axes[idx].grid(True, alpha=0.3)
            axes[idx].xaxis.set_major_formatter(
                FuncFormatter(self._plain_number_formatter)
            )
            axes[idx].yaxis.set_major_formatter(
                FuncFormatter(self._plain_number_formatter)
            )

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    def plot_time_series_comparison(
        self,
        save_path: Optional[str] = None,
        n_points: int = 200,
    ):
        """
        Plot actual vs predicted time-series for a subset of the test set.

        Args:
            save_path: Optional file path to save figure.
            n_points: Number of points to display for readability.
        """
        n_models = len(self.results)
        if n_models == 0:
            print("No model results available to plot.")
            return

        fig, axes = plt.subplots(
            n_models, 1, figsize=(11, 4.8 * n_models), squeeze=False
        )
        axes = axes.flatten()

        for idx, (model_name, results) in enumerate(self.results.items()):
            y_true = results["y_true"]
            y_pred = results["y_pred"]

            sample_n = min(n_points, len(y_true))

            axes[idx].plot(
                y_true[:sample_n],
                linewidth=2,
                alpha=0.9,
                label="Actual Price",
            )
            axes[idx].plot(
                y_pred[:sample_n],
                linewidth=2,
                alpha=0.9,
                label="Predicted Price",
            )

            axes[idx].set_title(
                f"Actual vs Predicted Gold Prices ({model_name}, Test Set Sample)",
                fontsize=12,
            )
            axes[idx].set_xlabel("Test Set Time Index", fontsize=11)
            axes[idx].set_ylabel("Gold Price (USD)", fontsize=11)
            axes[idx].legend(frameon=False)
            axes[idx].grid(True, alpha=0.3)
            axes[idx].yaxis.set_major_formatter(
                FuncFormatter(self._plain_number_formatter)
            )

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    def plot_residuals(self, save_path: Optional[str] = None):
        """
        Plot residual analysis in a cleaner journal-style format.
        """
        n_models = len(self.results)
        if n_models == 0:
            print("No model results available to plot.")
            return

        fig, axes = plt.subplots(
            n_models, 1, figsize=(9, 4.8 * n_models), squeeze=False
        )
        axes = axes.flatten()

        for idx, (model_name, results) in enumerate(self.results.items()):
            y_true = results["y_true"]
            y_pred = results["y_pred"]
            residuals = y_true - y_pred

            axes[idx].scatter(y_pred, residuals, alpha=0.5, s=18)
            axes[idx].axhline(y=0, linestyle="--", linewidth=1.5)
            axes[idx].set_title(
                f"Residual Error vs Predicted Gold Price ({model_name})",
                fontsize=12,
            )
            axes[idx].set_xlabel("Predicted Gold Price (USD)", fontsize=11)
            axes[idx].set_ylabel("Residual Error (USD)", fontsize=11)
            axes[idx].grid(True, alpha=0.3)
            axes[idx].xaxis.set_major_formatter(
                FuncFormatter(self._plain_number_formatter)
            )
            axes[idx].yaxis.set_major_formatter(
                FuncFormatter(self._plain_number_formatter)
            )

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    def plot_rolling_error(
        self,
        save_path: Optional[str] = None,
        window_size: int = 50,
    ):
        """
        Plot rolling MSE over time for each model.

        Args:
            save_path: Optional file path to save figure.
            window_size: Rolling window size for MSE calculation.
        """
        if len(self.results) == 0:
            print("No model results available to plot.")
            return

        fig, ax = plt.subplots(figsize=(10, 5.5))

        plotted_any = False
        for model_name, results in self.results.items():
            y_true = results["y_true"]
            y_pred = results["y_pred"]

            if len(y_true) < window_size:
                continue

            rolling_mse = []
            for i in range(len(y_true) - window_size + 1):
                window_true = y_true[i : i + window_size]
                window_pred = y_pred[i : i + window_size]
                mse = np.mean((window_true - window_pred) ** 2)
                rolling_mse.append(mse)

            ax.plot(rolling_mse, linewidth=2, label=model_name)
            plotted_any = True

        if not plotted_any:
            print(
                f"Skipping rolling error plot. Not enough observations for window_size={window_size}."
            )
            plt.close(fig)
            return

        ax.set_title(
            f"Rolling Prediction Error Over Time (Window Size = {window_size})",
            fontsize=13,
        )
        ax.set_xlabel("Test Set Window Index", fontsize=11)
        ax.set_ylabel("Rolling MSE", fontsize=11)
        ax.legend(frameon=False)
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(FuncFormatter(self._plain_number_formatter))

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    def generate_comprehensive_report(self, save_dir: str = "./results"):
        """
        Generate a comprehensive evaluation report with cleaner figures
        and a readable metrics table.

        Args:
            save_dir: Directory to save figures and table.

        Returns:
            Metrics DataFrame.
        """
        os.makedirs(save_dir, exist_ok=True)

        print("=" * 60)
        print("GOLD PRICE PREDICTION MODEL EVALUATION REPORT")
        print("=" * 60)

        print("\n1. PERFORMANCE METRICS COMPARISON")
        print("-" * 40)
        metrics_df = self.create_metrics_table()
        print(metrics_df.to_string(index=False))

        print("\n2. BEST MODEL BY METRIC")
        print("-" * 30)
        for metric in ["MSE", "RMSE", "MAE", "MAPE"]:
            if metric in metrics_df.columns:
                best_idx = metrics_df[metric].idxmin()
                best_model = metrics_df.loc[best_idx, "Model"]
                best_value = metrics_df.loc[best_idx, metric]
                print(f"{metric}: {best_model} ({best_value:.2f})")

        print("\n3. GENERATING VISUALIZATIONS...")
        self.plot_metrics_comparison(
            os.path.join(save_dir, "figure_1_metrics_comparison.png")
        )
        self.plot_residuals(os.path.join(save_dir, "figure_2_residuals.png"))
        self.plot_time_series_comparison(
            os.path.join(save_dir, "figure_3_time_series_comparison.png"),
            n_points=200,
        )
        self.plot_training_history(
            os.path.join(save_dir, "figure_4_training_history.png")
        )
        self.plot_rolling_error(
            os.path.join(save_dir, "figure_5_rolling_error.png"),
            window_size=50,
        )

        # Optional diagnostic scatter plot
        self.plot_predictions_scatter(
            os.path.join(save_dir, "diagnostic_actual_vs_predicted_scatter.png")
        )

        self.save_metrics_table(os.path.join(save_dir, "table_1_metrics.csv"))

        print(f"\n4. RESULTS SAVED TO: {save_dir}")
        print("=" * 60)

        return metrics_df


def analyze_model_stability(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    window_size: int = 50,
) -> dict:
    """
    Analyze model stability across different time windows.

    Args:
        y_true: True values.
        y_pred: Predicted values.
        window_size: Size of rolling window for stability analysis.

    Returns:
        Dictionary with stability metrics.
    """
    if len(y_true) < window_size:
        raise ValueError(
            f"window_size={window_size} is larger than the available "
            f"number of observations={len(y_true)}."
        )

    rolling_errors = []
    for i in range(len(y_true) - window_size + 1):
        window_true = y_true[i : i + window_size]
        window_pred = y_pred[i : i + window_size]
        mse = np.mean((window_true - window_pred) ** 2)
        rolling_errors.append(mse)

    rolling_errors = np.array(rolling_errors)

    mean_error = np.mean(rolling_errors)
    volatility = np.std(rolling_errors) / mean_error if mean_error != 0 else np.nan

    return {
        "mean_rolling_error": float(np.mean(rolling_errors)),
        "std_rolling_error": float(np.std(rolling_errors)),
        "min_rolling_error": float(np.min(rolling_errors)),
        "max_rolling_error": float(np.max(rolling_errors)),
        "error_volatility": float(volatility),
    }