# Forecasting




## Overview

- This script is a small, modular time-series forecasting pipeline for next-step log returns of a stock ticker.
- Data is pulled via `yfinance`, transformed into log returns, windowed into supervised samples, standardized, and fed into a simple MLP regressor in PyTorch.
- It uses chronological splitting (train/val/test), early stopping, and optional plotting.




## Configuration

- `ForecastConfig` (dataclass)
    - Role: Centralizes all tunable hyperparameters and runtime settings.
    - Fields cover data source (`ticker`, `period`, `price_col`), modeling (`lookback`, `horizon`, `hidden_sizes`, `dropout`), training (`batch_size`, `epochs`, `lr`, `weight_decay`, `patience`), split ratios, random seed, and plotting toggle.
    - Comment: Good single-source configuration object; easy to extend for additional features.




## Data Utilities

- `set_seed(seed: int) -> None`
    - Purpose: Ensures reproducibility across NumPy and `PyTorch` randomness.
    - Comment: Only covers CPU seeds; if you later use CUDA deterministically, you may want to set `torch.cuda.manual_seed_all` and configure deterministic flags.
- `fetch_prices(cfg: ForecastConfig) -> pd.Series`
    - Purpose: Downloads adjusted OHLCV data via Yahoo Finance and returns the chosen price column.
    - Comment: Uses `auto_adjust=True` to account for splits/dividends. It validates column presence and emptiness.
- `compute_log_returns(prices: pd.Series) -> np.ndarray`
    - Purpose: Converts a price series to log returns for modeling stability.
    - Comment: Returns `float32` NumPy array for efficient Torch ingestion.
- `make_windows(series: np.ndarray, lookback: int, horizon: int) -> Tuple[np.ndarray, np.ndarray]`
    - Purpose: Creates supervised learning samples from a 1D series.
    - Comment: Produces `X` with shape (`n_samples`, `lookback`) and y with shape (`n_samples`), where `y` is the value `horizon` steps ahead.
- `chronological_split(X, y, train_frac, val_frac) -> Tuple[np.ndarray, ...]`
    - Purpose: Splits data into train/val/test in time order.
    - Comment: Avoids leakage by not shuffling; validates that test set exists.
- `standardize_features(X_train, X_val, X_test) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]`
    - Purpose: Fits a `StandardScaler` on training data only and applies to all splits.
    - Comment: Flattens to 2D before scaling; keeps scaler for potential inverse transforms.
- `build_loaders(...) -> Dict[str, DataLoader]`
    - Purpose: Wraps split arrays into PyTorch DataLoaders.
    - Comment: Targets are reshaped to (`N`, `1`) to match a single-output regressor. Shuffling only applies to training.




## Model Definition

- `class MLP(nn.Module)`
    - Purpose: A fully-connected regressor over flattened lookback windows.
    - Structure: Linear → ReLU → (Dropout) for each hidden layer, final Linear to 1 output.
    - Comment: Suitable for small baseline; no explicit temporal modeling beyond the window.
    - `__init__(lookback, hidden_sizes, dropout)`
        - Comment: Builds layers dynamically based on hidden_sizes, with optional dropout.
    - `forward(x)`
        - Comment: Straightforward forward pass through the sequential stack.




## Training

- `class EarlyStopper`
    - Purpose: Implements early stopping based on validation loss.
    - Comment: Stores the best model weights and restores them at the end.
    - `__init__(patience)`
        - Comment: Initializes tracking state and patience counter.
    - `step(val_loss, model) -> bool`
        - Comment: Updates the best checkpoint if validation improves; otherwise decrements patience. Returns True when training should stop.
    - `restore_best(model)`
        - Comment: Loads the best saved weights into the model if any were recorded.
- `train_model(model, loaders, device, epochs, lr, weight_decay, patience) -> None`
    - Purpose: Trains the model with AdamW and early stopping.
    - Comment: Uses MSELoss; prints validation loss every 10 epochs; restores best checkpoint after stopping.




## Evaluation & Visualization

- `evaluate(model, loader, device) -> Tuple[np.ndarray, np.ndarray]`
    - Purpose: Computes predictions and regression metrics on a data split.
    - Comment: Returns prediction array, true array, MSE, and MAE. Internally aggregates batches
      and computes metrics on NumPy arrays.
- `directional_accuracy(preds, trues) -> float`
    - Purpose: Measures sign agreement between predictions and targets.
    - Comment: Provides a simple “up/down” accuracy independent of magnitude.
- `plot_predictions(test_true, test_pred, cfg) -> None`
    - Purpose: Plots true vs predicted test returns.
    - Comment: Simple overlay plot for sanity checking; labeled with ticker.




## Orchestration

- `run(cfg: ForecastConfig) -> None`
    - Purpose: End-to-end pipeline.
    - Flow:
        1. Seed RNGs and choose device.
        2. Download prices and compute log returns.
        3. Window data for supervised learning.
        4. Split chronologically.
        5. Standardize features and build DataLoaders.
        6. Train MLP with early stopping.
        7. Evaluate on test set and print MSE/MAE + directional accuracy.
        8. Optionally plot predictions.
    - Comment: Raises early if not enough data to form windows.
- `parse_args() -> ForecastConfig`
    - Purpose: CLI interface for configuring the run.
    - Comment: Parses args with defaults; converts `hidden_sizes` list to tuple.
- `if __name__ == "__main__": run(parse_args())`
    - Comment: Standard CLI entry point.




## Code Structure

<img src="diagram.svg" width="40%"/>




## Output Draft

```
Using device: cpu
epoch  10  val_mse=0.000704
epoch  20  val_mse=0.000494
epoch  30  val_mse=0.000413
epoch  40  val_mse=0.000354
epoch  50  val_mse=0.000318
epoch  60  val_mse=0.000304
epoch  70  val_mse=0.000288
epoch  80  val_mse=0.000277
epoch  90  val_mse=0.000270
epoch 100  val_mse=0.000270
epoch 110  val_mse=0.000271
Early stopping.
TEST  MSE=0.000510  MAE=0.015613
TEST  Directional accuracy: 0.516
```

- Looks good—training is stable and early stopping kicked in around epoch 110.
- Test metrics are reasonable for next-step returns (very noisy), and directional accuracy is ~0.51, which is close to coin-flip.
- If you want to try improving signal, I can suggest a few options:
    1. Increase horizon (e.g., 5–10) and compare.
    2. Add features (volume, volatility, moving averages).
    3. Try a simple recurrent model (GRU/LSTM).
