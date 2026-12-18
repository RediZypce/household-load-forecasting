"""Train and score one forecaster; write its scores, settings and training history.

Usage examples
    python src/train.py naive_day
    python src/train.py gru --window 336 --loss l1 --epochs 20 --patience 4 --tag gru_final
Models: naive_day, naive_week, linear, cnn, lstm, gru, transformer

Output
    results/runs/<tag>.json           MAE/RMSE on train/val/test, settings, per-epoch history
    results/predictions/<tag>.npy     test forecasts (with --save_preds)
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

from config import DEFAULT_WINDOW, HORIZON, PRED_DIR, RUNS_DIR
from dataset import HourlyData, load_hourly_data, make_windows, split_origins, targets
from models import build_model, count_parameters

BATCH_SIZE = 256
EVAL_BATCH_SIZE = 1024
GRAD_CLIP_NORM = 1.0
MIN_IMPROVEMENT = 1e-4      # val MAE must drop by at least this much to reset patience


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("model")
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="input length in hours")
    p.add_argument("--hidden", type=int, default=64, help="hidden size / channels")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--loss", choices=["mse", "l1"], default="mse")
    p.add_argument("--epochs", type=int, default=25, help="maximum epochs")
    p.add_argument("--patience", type=int, default=5, help="early-stopping patience (epochs)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2, help="CPU threads for this run")
    p.add_argument("--tag", default="", help="output name (default: model name)")
    p.add_argument("--save_preds", action="store_true")
    return p.parse_args()


def mae_rmse(pred: np.ndarray, actual: np.ndarray) -> dict:
    """Mean absolute error and root mean squared error, in kWh, over all 24 hours."""
    err = pred - actual
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean()))}


# ------------------------------------------------------------------ baselines
def naive_forecasts(data: HourlyData, splits: dict, lag: int) -> dict:
    """Repeat the values from `lag` hours ago (24 = same hours yesterday, 168 = last week)."""
    return {name: np.stack([data.kwh[t - lag:t - lag + HORIZON] for t in origins])
            for name, origins in splits.items()}


def linear_forecasts(data: HourlyData, splits: dict, window: int) -> dict:
    """Ridge regression from the flattened window to the 24 scaled targets."""
    X_train, Y_train = make_windows(data, splits["train"], window)
    model = Ridge(alpha=1.0).fit(X_train.reshape(len(X_train), -1),
                                 (Y_train - data.mean) / data.std)
    preds = {}
    for name, origins in splits.items():
        X, _ = make_windows(data, origins, window)
        preds[name] = model.predict(X.reshape(len(X), -1)) * data.std + data.mean
    return preds


# ------------------------------------------------------------------ neural networks
def predict(net: nn.Module, X: torch.Tensor, data: HourlyData) -> np.ndarray:
    """Forecast in batches and undo the scaling (back to kWh)."""
    net.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(X), EVAL_BATCH_SIZE):
            chunks.append(net(X[i:i + EVAL_BATCH_SIZE]))
    return torch.cat(chunks).numpy() * data.std + data.mean


def train_network(net: nn.Module, tensors: dict, data: HourlyData, args) -> tuple[list, int]:
    """Adam + gradient clipping; early stopping on validation MAE; best weights restored.

    Returns the per-epoch history and the number of epochs run.
    """
    loss_fn = nn.functional.l1_loss if args.loss == "l1" else nn.functional.mse_loss
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    X_train, Y_train = tensors["train"]
    Y_train_scaled = (Y_train - data.mean) / data.std      # the network learns scaled targets
    X_val, Y_val = tensors["val"]

    best_val_mae, best_state, epochs_without_gain, history = float("inf"), None, 0, []
    for epoch in range(1, args.epochs + 1):
        net.train()
        order = torch.randperm(len(X_train))
        running_loss = 0.0
        for start in range(0, len(X_train), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            loss = loss_fn(net(X_train[batch]), Y_train_scaled[batch])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP_NORM)   # guards RNN spikes
            optimizer.step()
            running_loss += loss.item() * len(batch)

        val_mae = mae_rmse(predict(net, X_val, data), Y_val.numpy())["mae"]
        history.append({"epoch": epoch, "train_loss": running_loss / len(X_train),
                        "val_mae": val_mae})
        print(f"  epoch {epoch:2d}  train {args.loss} {history[-1]['train_loss']:.4f}  "
              f"val MAE {val_mae:.4f}", flush=True)

        if val_mae < best_val_mae - MIN_IMPROVEMENT:
            best_val_mae, epochs_without_gain = val_mae, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= args.patience:
                break

    net.load_state_dict(best_state)           # keep the epoch with the best validation MAE
    return history, len(history)


def neural_forecasts(data: HourlyData, splits: dict, args, record: dict) -> dict:
    net = build_model(args.model, data.features.shape[1], args.window, args.hidden,
                      args.layers, args.dropout)
    record["params"] = count_parameters(net)
    tensors = {name: [torch.from_numpy(a) for a in make_windows(data, origins, args.window)]
               for name, origins in splits.items()}
    record["history"], record["epochs_run"] = train_network(net, tensors, data, args)
    return {name: predict(net, tensors[name][0], data) for name in splits}


# ------------------------------------------------------------------ main
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)

    data = load_hourly_data()
    splits = split_origins(data.index)
    record = {"model": args.model, "window": args.window, "hidden": args.hidden,
              "lr": args.lr, "dropout": args.dropout, "layers": args.layers, "loss": args.loss,
              "seed": args.seed, "max_epochs": args.epochs, "patience": args.patience,
              **{f"n_{name}": len(o) for name, o in splits.items()}}
    started = time.time()

    if args.model in ("naive_day", "naive_week"):
        preds = naive_forecasts(data, splits, lag=24 if args.model == "naive_day" else 168)
    elif args.model == "linear":
        preds = linear_forecasts(data, splits, args.window)
    else:
        preds = neural_forecasts(data, splits, args, record)

    for name, origins in splits.items():
        record[name] = mae_rmse(preds[name], targets(data, origins))
    record["seconds"] = round(time.time() - started, 1)

    tag = args.tag or args.model
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RUNS_DIR / f"{tag}.json", "w") as f:
        json.dump(record, f, indent=1)
    if args.save_preds:
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        np.save(PRED_DIR / f"{tag}.npy", preds["test"].astype(np.float32))
        np.save(PRED_DIR / "test_origins.npy", splits["test"])
    print(f"{tag}: val MAE {record['val']['mae']:.4f} | test MAE {record['test']['mae']:.4f} "
          f"RMSE {record['test']['rmse']:.4f} | {record.get('epochs_run', '-')} epochs, "
          f"{record['seconds']} s")


if __name__ == "__main__":
    main()
