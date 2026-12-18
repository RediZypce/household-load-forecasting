"""Collect every run into the CSV tables used in the report (results/tables/).

The best model is chosen on VALIDATION MAE. Test scores are only reported, never used to choose.
Usage:  python src/summarize.py
"""
import json

import numpy as np
import pandas as pd

from config import PRED_DIR, RESULTS_DIR, RUNS_DIR, TABLES_DIR
from dataset import load_hourly_data, targets

DISPLAY_NAMES = {"naive_day": "Naive (same hour yesterday)", "naive_week": "Naive (same hour last week)",
                 "linear": "Linear (ridge)", "cnn": "1D CNN", "lstm": "LSTM", "gru": "GRU",
                 "transformer": "Transformer", "gru_final": "GRU, tuned (336 h, L1)"}
SEEDED = ["cnn", "lstm", "gru", "transformer", "gru_final"]      # trained with seeds 0, 1, 2
BASELINE = "naive_day"      # the stronger naive baseline on test (0.478 vs 0.524 kWh)


def load_run(tag: str) -> dict:
    with open(RUNS_DIR / f"{tag}.json") as f:
        return json.load(f)


def model_comparison() -> pd.DataFrame:
    """One row per model: seed-0 scores, plus mean and std over seeds where available."""
    base_mae = load_run(BASELINE)["test"]["mae"]
    rows = []
    for tag, name in DISPLAY_NAMES.items():
        run = load_run(tag)
        row = {"key": tag, "model": name, "params": run.get("params"),
               "epochs": run.get("epochs_run"), "minutes": round(run["seconds"] / 60, 1),
               "val_mae": run["val"]["mae"], "test_mae": run["test"]["mae"],
               "test_rmse": run["test"]["rmse"],
               "gain_vs_naive_pct": 100 * (1 - run["test"]["mae"] / base_mae)}
        if tag in SEEDED:
            seeds = [load_run(t) for t in (tag, f"{tag}_s1", f"{tag}_s2")]
            for split, metric in [("val", "mae"), ("test", "mae"), ("test", "rmse")]:
                vals = [s[split][metric] for s in seeds]
                row[f"{split}_{metric}_mean"] = float(np.mean(vals))
                row[f"{split}_{metric}_std"] = float(np.std(vals, ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def seed_table() -> pd.DataFrame:
    rows = []
    for tag in SEEDED:
        for seed, run_tag in enumerate((tag, f"{tag}_s1", f"{tag}_s2")):
            run = load_run(run_tag)
            rows.append({"model": DISPLAY_NAMES[tag], "seed": seed, "epochs": run["epochs_run"],
                         "val_mae": run["val"]["mae"], "test_mae": run["test"]["mae"],
                         "test_rmse": run["test"]["rmse"]})
    return pd.DataFrame(rows)


def tuning_table() -> pd.DataFrame:
    """GRU variants that each change ONE setting from the default (168 h, 64 units, lr 1e-3,
    dropout 0.1, MSE); delta = change in validation MAE (negative = better)."""
    default = load_run("gru")
    variants = {"gru": "Default (168 h, 64 units, lr 1e-3, dropout 0.1, MSE)",
                "gru_w24": "Window 24 h", "gru_w72": "Window 72 h", "gru_w336": "Window 336 h",
                "tune_l1": "L1 loss instead of MSE", "tune_h128": "Hidden size 128",
                "tune_lr3e-4": "Learning rate 3e-4", "tune_do03": "Dropout 0.3",
                "gru_final_mse": "Window 336 h + MSE (20 ep, patience 4)",
                "gru_final": "Window 336 h + L1 (20 ep, patience 4)"}
    rows = []
    for tag, change in variants.items():
        run = load_run(tag)
        rows.append({"key": tag, "change": change, "epochs": run.get("epochs_run"),
                     "val_mae": run["val"]["mae"],
                     "delta_val_mae": run["val"]["mae"] - default["val"]["mae"],
                     "test_mae": run["test"]["mae"], "test_rmse": run["test"]["rmse"]})
    return pd.DataFrame(rows)


def error_breakdowns(data, origins, actual):
    """Test MAE by forecast step (1..24 h ahead) and by hour of day of the target."""
    preds = {k: np.load(PRED_DIR / f"{k}.npy") for k in ["naive_day", "linear", "gru", "gru_final_mse", "gru_final"]}
    hour_of_target = np.asarray(data.index.hour)[origins[:, None] + np.arange(24)]
    by_step = pd.DataFrame({k: np.abs(p - actual).mean(0) for k, p in preds.items()})
    by_step.insert(0, "hours_ahead", np.arange(1, 25))
    by_hour = pd.DataFrame({k: [np.abs(p - actual)[hour_of_target == h].mean() for h in range(24)]
                            for k, p in preds.items()})
    by_hour.insert(0, "hour_of_day", np.arange(24))
    return preds, by_step, by_hour


def flatness(preds, actual) -> pd.DataFrame:
    """How 'flat' each forecast is: spread, quiet hours and peak hours, predicted vs actual."""
    quiet = actual <= np.median(actual)
    peak = actual >= np.quantile(actual, 0.9)
    rows = [{"series": "actual", "std": actual.std(), "mean_quiet_half": actual[quiet].mean(),
             "mean_top10pct": actual[peak].mean(), "mean": actual.mean(), "median": np.median(actual)}]
    for k in ["gru_final_mse", "gru_final"]:
        p = preds[k]
        rows.append({"series": k, "std": p.std(), "mean_quiet_half": p[quiet].mean(),
                     "mean_top10pct": p[peak].mean(), "mean": p.mean(), "median": np.median(p)})
    return pd.DataFrame(rows)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    data = load_hourly_data()
    origins = np.load(PRED_DIR / "test_origins.npy")
    actual = targets(data, origins)

    comparison = model_comparison()
    best = comparison[~comparison.key.str.startswith("naive")].sort_values("val_mae").iloc[0]
    preds, by_step, by_hour = error_breakdowns(data, origins, actual)
    hours_won = int((by_hour["gru_final"] < by_hour["naive_day"]).sum())

    tables = {"model_comparison": comparison, "seeds": seed_table(), "tuning": tuning_table(),
              "error_by_hours_ahead": by_step, "error_by_hour_of_day": by_hour,
              "flatness": flatness(preds, actual)}
    for name, table in tables.items():
        table.round(4).to_csv(TABLES_DIR / f"{name}.csv", index=False)

    summary = {"best_by_val": best.key, "best_test_mae": best.test_mae,
               "baseline_test_mae": float(comparison.set_index("key").loc[BASELINE, "test_mae"]),
               "gain_vs_baseline_pct": best.gain_vs_naive_pct,
               "hours_of_day_beating_baseline": hours_won,
               "test_target_mean": float(actual.mean()), "test_target_median": float(np.median(actual))}
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)

    pd.set_option("display.width", 200)
    print(comparison.drop(columns=["key"]).round(4).to_string(index=False))
    print(tables["tuning"].round(4).to_string(index=False))
    print(tables["flatness"].round(3).to_string(index=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
