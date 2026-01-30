#!/usr/bin/env python3
"""Interactive Plotly visualization for forecasting.py returns."""

import argparse

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

from forecasting import (
    ForecastConfig,
    MLP,
    build_loaders,
    chronological_split,
    fetch_prices,
    make_windows,
    set_seed,
    standardize_features,
    train_model,
    directional_accuracy,
)


def build_return_series(cfg: ForecastConfig):
    prices = fetch_prices(cfg)
    returns_series = np.log(prices).diff().dropna()
    return returns_series


def target_index(returns_index, lookback: int, horizon: int):
    idx = []
    for t in range(lookback, len(returns_index) - horizon + 1):
        idx.append(returns_index[t + horizon - 1])
    return np.array(idx)


def plot_interactive_returns(
    dates,
    true_returns: np.ndarray,
    pred_returns: np.ndarray,
    cfg: ForecastConfig,
    mse: float,
    mae: float,
):
    residuals = pred_returns - true_returns

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            f"{cfg.ticker} test returns: true vs pred",
            "Residuals (pred - true)",
        ),
    )
    fig.add_trace(
        go.Scatter(x=dates, y=true_returns, mode="lines", name="true"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=dates, y=pred_returns, mode="lines", name="pred"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=dates, y=residuals, mode="lines", name="residual"),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=700,
        title=(f"{cfg.ticker} return forecast | " f"MSE={mse:.6f} MAE={mae:.6f}"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="log return", row=1, col=1)
    fig.update_yaxes(title_text="residual", row=2, col=1)
    fig.update_xaxes(title_text="date", row=2, col=1)
    return fig


def run(cfg: ForecastConfig, save_html: str | None, show: bool) -> None:
    set_seed(cfg.seed)

    returns_series = build_return_series(cfg)
    returns = returns_series.to_numpy(dtype=np.float32)
    X, y = make_windows(returns, cfg.lookback, cfg.horizon)
    if len(X) == 0:
        raise ValueError("Not enough data to build any training windows.")

    X_train, y_train, X_val, y_val, X_test, y_test = chronological_split(
        X, y, train_frac=cfg.train_frac, val_frac=cfg.val_frac
    )
    X_train_s, X_val_s, X_test_s, _ = standardize_features(X_train, X_val, X_test)
    loaders = build_loaders(
        X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, batch_size=cfg.batch_size
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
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

    # Evaluation on the test loader.
    model.eval()
    preds, trues = [], []
    for xb, yb in loaders["test"]:
        xb, yb = xb.to(device), yb.to(device)
        out = model(xb)
        preds.append(out.squeeze(1).detach().cpu().numpy())
        trues.append(yb.squeeze(1).detach().cpu().numpy())
    pred_arr = np.concatenate(preds)
    true_arr = np.concatenate(trues)
    mse = float(np.mean((pred_arr - true_arr) ** 2))
    mae = float(np.mean(np.abs(pred_arr - true_arr)))

    print(f"TEST  MSE={mse:.6f}  MAE={mae:.6f}")
    print(f"TEST  Directional accuracy: {directional_accuracy(pred_arr, true_arr):.3f}")

    n_samples = len(X)
    train_end = int(cfg.train_frac * n_samples)
    val_end = int((cfg.train_frac + cfg.val_frac) * n_samples)
    dates = target_index(returns_series.index, cfg.lookback, cfg.horizon)[val_end:]

    fig = plot_interactive_returns(dates, true_arr, pred_arr, cfg, mse, mae)
    if save_html:
        fig.write_html(save_html)
        print(f"Saved interactive plot to {save_html}")
    if show:
        fig.show()


def parse_args() -> tuple[ForecastConfig, str | None, bool]:
    parser = argparse.ArgumentParser(
        description="Interactive Plotly view of forecasting.py returns."
    )
    parser.add_argument("--ticker", default="AAPL", help="Ticker to download.")
    parser.add_argument("--period", default="10y", help="History period.")
    parser.add_argument("--price-col", default="Close", help="Price column.")
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[128, 64])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--save-html",
        default=None,
        help="Optional path to save the interactive plot as HTML.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open a browser window for the plot.",
    )
    args = parser.parse_args()
    cfg = ForecastConfig(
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
        plot=False,
    )
    return cfg, args.save_html, not args.no_show


if __name__ == "__main__":
    cfg, save_html, show = parse_args()
    run(cfg, save_html, show)
