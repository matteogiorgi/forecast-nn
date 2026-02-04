# A small, modular time-series forecasting script.
# Install prerequisites locally if needed: yfinance torch numpy pandas scikit-learn matplotlib


import argparse
from dataclasses import dataclass
from typing import Dict, Iterable, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import yfinance as yf


# CONFIGURATION
# ¯¯¯¯¯¯¯¯¯¯¯¯¯


@dataclass
class ForecastConfig:
    ticker: str = "AAPL"
    period: str = "10y"
    price_col: str = "Close"
    lookback: int = 60
    horizon: int = 1
    train_frac: float = 0.8
    val_frac: float = 0.1
    batch_size: int = 256
    epochs: int = 200
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 10
    hidden_sizes: Sequence[int] = (128, 64)
    dropout: float = 0.1
    seed: int = 7
    plot: bool = False


# DATA UTILITIES
# ¯¯¯¯¯¯¯¯¯¯¯¯¯¯


def set_seed(seed: int) -> None:
    """Seed both torch and numpy to make every stochastic step repeatable.

    This covers weight initialization, shuffling in DataLoaders, and any
    random sampling inside numpy-based preprocessing to ease debugging
    and reproducibility.
    """
    # Seed PyTorch's RNG (covers CUDA as well when available)
    torch.manual_seed(seed)
    # Seed NumPy for deterministic preprocessing steps
    np.random.seed(seed)


def fetch_prices(cfg: ForecastConfig) -> pd.Series:
    """Download adjusted OHLCV data for the ticker and return the chosen price column.

    Uses yfinance with auto adjustment so dividends/splits are accounted for,
    validates the requested column, drops missing rows, and raises if nothing
    usable is returned to fail fast on bad inputs.
    """
    # Pull historical OHLCV prices with corporate actions adjusted in-place
    df = yf.download(cfg.ticker, period=cfg.period, auto_adjust=True, progress=False)
    # Ensure the requested price column exists before proceeding
    if cfg.price_col not in df:
        raise ValueError(f"Column {cfg.price_col} not found in downloaded data.")
    # Drop rows with missing values to avoid NaNs in downstream math
    series = df[cfg.price_col].dropna()
    if series.empty:
        raise ValueError("No data downloaded; check ticker or period.")
    return series


def compute_log_returns(prices: pd.Series) -> np.ndarray:
    """Convert a price series into log returns suitable for modeling.

    Applies log-differencing to stabilize variance and removes the leading NaN
    produced by diff, returning a contiguous float32 numpy array.
    """
    # Log-difference the price series and remove the leading NaN from diff
    returns = np.log(prices).diff().dropna()
    return returns.to_numpy(dtype=np.float32)


def make_windows(
    series: np.ndarray, lookback: int, horizon: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice a 1D series into overlapping lookback windows and next-step targets.

    For each index t, collects the previous `lookback` points as features and
    the value `horizon` steps ahead as the target, producing shape
    (n_samples, lookback) for X and (n_samples,) for y.
    """
    X, y = [], []
    for t in range(lookback, len(series) - horizon + 1):
        # Use the previous `lookback` points as the feature window
        X.append(series[t - lookback : t])
        # Predict the value `horizon` steps ahead as the target
        y.append(series[t + horizon - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def chronological_split(
    X: np.ndarray, y: np.ndarray, train_frac: float, val_frac: float
) -> Tuple[np.ndarray, ...]:
    """Split sequences into contiguous train/val/test blocks in time order.

    Preserves temporal ordering (no shuffling) to avoid lookahead bias, and
    validates that the provided fractions leave room for a test segment.
    """
    # Total number of available samples
    n = len(X)
    if not 0 < train_frac < 1 or not 0 <= val_frac < 1:
        raise ValueError("train_frac and val_frac must be in (0,1).")
    if train_frac + val_frac >= 1:
        raise ValueError("train_frac + val_frac must be < 1 to leave test data.")
    # Compute boundaries for contiguous train and validation segments
    train_end = int(train_frac * n)
    val_end = int((train_frac + val_frac) * n)
    return (
        X[:train_end],
        y[:train_end],
        X[train_end:val_end],
        y[train_end:val_end],
        X[val_end:],
        y[val_end:],
    )


def standardize_features(
    X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Fit a scaler on training data only and apply it to all splits.

    Ensures the validation/test sets are transformed with statistics learned
    from training data to avoid leakage, and returns the fitted scaler for
    any downstream inverse transforms if desired.
    """

    def to_2d(x: np.ndarray) -> np.ndarray:
        """Flatten higher-rank feature arrays to (n_samples, n_features)."""
        return x.reshape(len(x), -1)

    scaler = StandardScaler()
    # Fit scaler on training data only to avoid leakage
    X_train_s = scaler.fit_transform(to_2d(X_train))
    return (
        X_train_s,
        scaler.transform(to_2d(X_val)),
        scaler.transform(to_2d(X_test)),
        scaler,
    )


def build_loaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int,
) -> Dict[str, DataLoader]:
    """Wrap numpy splits into PyTorch DataLoaders with consistent tensor types.

    Converts each split into tensors, ensures targets are column vectors, and
    configures shuffling only for the training loader.
    """

    def to_dataset(X: np.ndarray, y: np.ndarray) -> TensorDataset:
        """Convert numpy arrays into a TensorDataset with a column vector target.

        Casts to float32 tensors and unsqueezes targets to shape (N, 1) to
        align with the regression head output.
        """
        X_t = torch.tensor(X, dtype=torch.float32)

        # Originally was:
        # y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        #
        # But there was a warning coming from a target tensor with an extra dimension.
        # I made build_loaders() robust by flattening y to 1D before adding the (N, 1) column.
        # That prevents y from becoming (N, 1, 1) if it was already column-shaped.

        # Ensure y is 1D before adding the column dimension:
        y_t = torch.tensor(np.asarray(y).reshape(-1), dtype=torch.float32).unsqueeze(1)
        return TensorDataset(X_t, y_t)

    return {
        "train": DataLoader(
            to_dataset(X_train, y_train), batch_size=batch_size, shuffle=True
        ),
        "val": DataLoader(
            to_dataset(X_val, y_val), batch_size=batch_size, shuffle=False
        ),
        "test": DataLoader(
            to_dataset(X_test, y_test), batch_size=batch_size, shuffle=False
        ),
    }


# MODEL DEFINITION
# ¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯


class MLP(nn.Module):
    def __init__(self, lookback: int, hidden_sizes: Sequence[int], dropout: float):
        """Simple feedforward regressor over flattened lookback windows.

        Builds a stack of Linear/ReLU/(optional Dropout) blocks based on the
        provided hidden sizes and ends with a single-unit regression head.
        """
        super().__init__()
        layers = []
        in_dim = lookback
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run inputs through the sequential MLP and return a column vector prediction."""
        return self.net(x)


# TRAINING LOOP WITH EARLY STOPPING
# ¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯


class EarlyStopper:
    def __init__(self, patience: int):
        """Track best validation loss and decide when to stop training.

        Records the best model weights seen so far and counts down when no
        improvement is observed, enabling restoration of the best checkpoint.
        """
        self.patience = patience
        self.best_loss = float("inf")
        self.best_state = None
        self.remaining = patience

    def step(self, val_loss: float, model: nn.Module) -> bool:
        """Update best checkpoint; return True when patience is exhausted.

        Saves a deep copy of parameters when validation loss improves by a
        small margin and resets the patience counter; otherwise decrements
        and signals termination when it reaches zero.
        """
        if val_loss < self.best_loss - 1e-6:
            self.best_loss = val_loss
            self.best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            self.remaining = self.patience
            return False
        self.remaining -= 1
        return self.remaining <= 0

    def restore_best(self, model: nn.Module) -> None:
        """Load the best observed weights back into the model if available."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def train_model(
    model: nn.Module,
    loaders: Dict[str, DataLoader],
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
) -> None:
    """Train the model with AdamW, tracking validation loss and early stopping.

    Iterates over epochs, performs forward/backward passes, evaluates on the
    validation set each epoch, logs progress periodically, and halts early
    when patience is exceeded while restoring the best checkpoint.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    stopper = EarlyStopper(patience)

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loaders["train"]:
            # Push batch to device for acceleration if available
            xb, yb = xb.to(device), yb.to(device)
            # Forward pass and compute MSE loss
            pred = model(xb)
            loss = loss_fn(pred, yb)
            # Standard backward pass and optimizer step
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_losses = []
            for xb, yb in loaders["val"]:
                # Evaluate on validation split without gradient tracking
                xb, yb = xb.to(device), yb.to(device)
                val_pred = model(xb)
                val_losses.append(loss_fn(val_pred, yb).item())
            val_loss = float(np.mean(val_losses)) if val_losses else float("inf")

        if epoch % 10 == 0:
            print(f"epoch {epoch:3d}  val_mse={val_loss:.6f}")

        if stopper.step(val_loss, model):
            print("Early stopping.")
            break

    stopper.restore_best(model)


# EVALUATION AND VISUALIZATION
# ¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute predictions and basic regression metrics on a data split.

    Runs the model in eval mode without gradients, aggregates predictions and
    targets across the loader, and reports arrays along with MSE/MAE scores.
    """
    model.eval()
    preds, trues = [], []
    loss_fn = nn.MSELoss()
    losses = []
    with torch.no_grad():
        for xb, yb in loader:
            # Keep tensors on the selected device during evaluation
            xb, yb = xb.to(device), yb.to(device)
            # Forward pass without tracking gradients
            out = model(xb)
            preds.append(out.squeeze(1).cpu().numpy())
            trues.append(yb.squeeze(1).cpu().numpy())
            # Track per-batch loss for optional diagnostics
            losses.append(loss_fn(out, yb).item())
    pred_arr = np.concatenate(preds)
    true_arr = np.concatenate(trues)
    # Compute regression metrics over the full concatenated arrays
    mse = float(np.mean((pred_arr - true_arr) ** 2))
    mae = float(np.mean(np.abs(pred_arr - true_arr)))
    return (pred_arr, true_arr, mse, mae)


def directional_accuracy(preds: np.ndarray, trues: np.ndarray) -> float:
    """Share of samples where the predicted sign matches the true sign.

    Compares the sign of each prediction to its target to quantify directional
    correctness independent of magnitude.
    """
    return float(np.mean((preds >= 0) == (trues >= 0)))


def plot_predictions(
    test_true: np.ndarray, test_pred: np.ndarray, cfg: ForecastConfig
) -> None:
    """Visualize true vs predicted returns for the held-out test set.

    Plots both series on a shared axis for a quick visual sanity check of
    temporal alignment and amplitude, and labels the plot with the ticker.
    """
    plt.figure(figsize=(10, 4))
    plt.plot(test_true, label="true")
    plt.plot(test_pred, label="pred")
    plt.legend()
    plt.title(f"{cfg.ticker} next-step log return prediction (test)")
    plt.tight_layout()
    plt.show()


# ORCHESTRATION
# ¯¯¯¯¯¯¯¯¯¯¯¯¯


def run(cfg: ForecastConfig) -> None:
    """End-to-end pipeline: fetch data, train forecaster, evaluate, and optionally plot.

    Orchestrates seeding, device selection, data prep, model training with
    early stopping, evaluation on held-out data, and optional visualization.
    Raises fast if insufficient history is available to build training windows.
    """
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1) Download and clean the raw price history
    prices = fetch_prices(cfg)
    # 2) Convert prices to stationary-ish log returns
    returns = compute_log_returns(prices)
    # 3) Assemble overlapping lookback windows and their targets
    X, y = make_windows(returns, cfg.lookback, cfg.horizon)
    if len(X) == 0:
        raise ValueError("Not enough data to build any training windows.")

    # 4) Chronologically split windows into train/val/test sets
    X_train, y_train, X_val, y_val, X_test, y_test = chronological_split(
        X, y, train_frac=cfg.train_frac, val_frac=cfg.val_frac
    )
    # 5) Fit scaler on training data and transform every split to zero-mean/unit-variance
    X_train_s, X_val_s, X_test_s, _ = standardize_features(X_train, X_val, X_test)
    # 6) Wrap splits in PyTorch DataLoaders for batching
    loaders = build_loaders(
        X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, batch_size=cfg.batch_size
    )

    # 7) Initialize the MLP regressor and train with early stopping
    model = MLP(cfg.lookback, cfg.hidden_sizes, cfg.dropout).to(device)
    train_model(
        model=model,
        loaders=loaders,
        device=device,
        epochs=cfg.epochs,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        patience=cfg.patience,
    )

    # 8) Evaluate on the held-out test set and report metrics
    test_pred, test_true, mse, mae = evaluate(model, loaders["test"], device)
    print(f"TEST  MSE={mse:.6f}  MAE={mae:.6f}")
    print(
        f"TEST  Directional accuracy: {directional_accuracy(test_pred, test_true):.3f}"
    )

    # 9) Optionally visualize prediction alignment over time
    if cfg.plot:
        plot_predictions(test_true, test_pred, cfg)


def parse_args() -> ForecastConfig:
    """Parse CLI arguments into a ForecastConfig dataclass instance.

    Sets reasonable defaults for a quick run, converts list arguments to tuples,
    and returns a fully-populated config ready for `run`.
    """
    parser = argparse.ArgumentParser(
        description="Train a simple next-step return forecaster."
    )
    parser.add_argument(
        "--ticker", default="AAPL", help="Ticker to download from Yahoo Finance."
    )
    parser.add_argument(
        "--period", default="10y", help="History period, e.g. 5y, 10y, max."
    )
    parser.add_argument(
        "--price-col", default="Close", help="Column to use from downloaded prices."
    )
    parser.add_argument(
        "--lookback", type=int, default=60, help="Lookback window length."
    )
    parser.add_argument(
        "--horizon", type=int, default=1, help="Prediction horizon (steps ahead)."
    )
    parser.add_argument(
        "--train-frac",
        type=float,
        default=0.8,
        help="Fraction of samples for training.",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.1,
        help="Fraction of samples for validation.",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size.")
    parser.add_argument(
        "--epochs", type=int, default=200, help="Maximum training epochs."
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument(
        "--weight-decay", type=float, default=1e-4, help="Weight decay."
    )
    parser.add_argument(
        "--patience", type=int, default=10, help="Early stopping patience."
    )
    parser.add_argument(
        "--hidden-sizes",
        type=int,
        nargs="+",
        default=[128, 64],
        help="Hidden layer sizes, space-separated.",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.1, help="Dropout probability."
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument(
        "--plot", action="store_true", help="Show matplotlib plot of test predictions."
    )
    args = parser.parse_args()
    return ForecastConfig(
        ticker=args.ticker,
        period=args.period,
        price_col=args.price_col,
        lookback=args.lookback,
        horizon=args.horizon,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        hidden_sizes=tuple(args.hidden_sizes),
        dropout=args.dropout,
        seed=args.seed,
        plot=args.plot,
    )


# RUN MAIN
# ¯¯¯¯¯¯¯¯

if __name__ == "__main__":
    run(parse_args())
