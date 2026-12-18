# Forecasting Household Electricity Consumption with Deep Learning

AIM 5007 Neural Networks and Deep Learning — Final Project (Fall 2026), Yeshiva University
Author: Redi Zypce

**Task.** Given the last 7 days of hourly electricity readings for one household, predict its
consumption for each of the next 24 hours. Scored with MAE and RMSE (kWh) on a held-out final
period (Jul 1 – Nov 25, 2010) that is never used for any modelling decision.

**Result.** Every learned model beats the stronger naive baseline ("same hours as yesterday").
The best model on validation — a 2-layer GRU with a 336-hour window trained with L1 loss —
reaches **test MAE 0.395 kWh, 17.5% below the baseline (0.478)**, and stays ahead across three
random seeds (0.394 ± 0.001).

| Model | Params | Val MAE | Test MAE | Test RMSE | Test MAE, 3 seeds |
|---|---:|---:|---:|---:|---:|
| Naive: same hours yesterday | 0 | 0.615 | 0.478 | 0.733 | – |
| Naive: same hours last week | 0 | 0.579 | 0.524 | 0.786 | – |
| Ridge regression | 20,184 | 0.467 | 0.428 | 0.584 | – |
| 1D CNN | 59,096 | 0.468 | 0.423 | 0.584 | 0.417 ± 0.006 |
| LSTM | 53,016 | 0.463 | 0.424 | 0.586 | 0.416 ± 0.008 |
| GRU | 40,152 | 0.465 | 0.413 | 0.583 | 0.416 ± 0.003 |
| Transformer encoder | 79,640 | 0.464 | 0.409 | 0.581 | 0.411 ± 0.001 |
| **GRU, tuned (336 h window, L1 loss)** | 40,152 | **0.458** | **0.395** | 0.591 | **0.394 ± 0.001** |

The final report is [`report/report.pdf`](report/report.pdf); the class presentation is in
[`presentation/`](presentation/).

## Where to find the evidence (no re-run needed)

| What | Where |
|---|---|
| Every training run: settings, epochs, per-epoch training loss and validation MAE, train/val/test scores | `results/runs/<run>.json` (26 runs) |
| Console output of every run | `logs/<run>.log`; the list of runs is `logs/jobs.txt` |
| Test-set forecasts of the main models | `results/predictions/<run>.npy` (+ `test_origins.npy`) |
| Model comparison, seed study, hyperparameter tuning, error by hour / horizon, flat-forecast diagnostic | `results/tables/*.csv` |
| Data-cleaning statistics (missing minutes, outages, hours kept) | `results/data_stats.json` |
| Headline numbers | `results/summary.json` |
| Figures used in the report | `figures/*.pdf` / `*.png` |
| All of the above, displayed with outputs saved | [`notebooks/results.ipynb`](notebooks/results.ipynb) |

## Data

UCI *Individual Household Electric Power Consumption* (Hebrail & Berard, 2006),
https://archive.ics.uci.edu/dataset/235 (DOI 10.24432/C58K54, CC BY 4.0): one reading per minute
from a house near Paris, Dec 2006 – Nov 2010 (2,075,259 readings). The raw data is not stored in
this repository; `src/download_data.py` fetches it.

Cleaning (`src/prepare_data.py`): 25,979 minutes (1.25%) are missing, 97% of them in long outages.
Gaps ≤ 60 min are linearly interpolated; longer gaps are filled with the same minute one week
earlier. Minutes are averaged to hourly kWh (34,560 hours, Dec 17 2006 – Nov 25 2010), and hour of
day and day of week are added as sine/cosine pairs.

## Method in brief

* **Split by time:** train until 2009-12-31, validation Jan–Jun 2010, test Jul–Nov 2010.
  Scaling uses training statistics only. Every hour is a forecast origin.
* **Fair comparison:** all models and window lengths are scored on the same 3,529 test forecasts.
* **Models:** naive (yesterday / last week), ridge regression, 1D CNN, LSTM, GRU, Transformer
  encoder — all predict the 24 hours at once.
* **Training:** Adam (lr 1e-3), batch 256, gradient clipping 1.0, dropout 0.1, early stopping on
  validation MAE (patience 5, max 25 epochs) with the best weights restored.
* **Tuning:** GRU, one setting at a time (window, hidden size, learning rate, dropout, loss);
  the two that helped (336 h window, L1 loss) were combined. Selection on validation MAE only.

## Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh          # download, clean, 26 training runs, tables, figures (~35 min, 14-core CPU)
jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb
cd report && pdflatex report && bibtex report && pdflatex report && pdflatex report
```

Train a single model, e.g. the final one:

```bash
python src/train.py gru --window 336 --loss l1 --epochs 20 --patience 4 --save_preds --tag gru_final
```

Runs are seeded and CPU-only (2 threads each); repeating a run reproduces its numbers.

## Code layout

```
src/
  config.py         paths, split dates, horizon, window limits
  download_data.py  fetch the UCI zip
  prepare_data.py   clean minutes -> hourly kWh + calendar features
  dataset.py        scaling, chronological split, window construction
  models.py         1D CNN, LSTM/GRU, Transformer encoder
  train.py          baselines, training loop, early stopping, scoring (CLI)
  summarize.py      collect runs into results/tables/*.csv
  make_figures.py   report figures
notebooks/results.ipynb   all intermediate and final results, with outputs
report/                   LaTeX source (IEEE template) and PDF
run_all.sh                end-to-end pipeline
```

Software: Python 3.13, PyTorch 2.15, scikit-learn 1.7, pandas 2.3, NumPy 2.3, matplotlib 3.10.
