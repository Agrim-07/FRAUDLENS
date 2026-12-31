# FraudLens

Finds suspicious card payments and says **why** each one was flagged, in plain words.

## Status

| Step | State |
|---|---|
| Load, check, hash and split the data by time | done |
| Train, compare and save models | done |
| Explain a flag with its top 3 reasons | next |
| Scoring API | planned |
| Dashboard of precision, recall and cost | planned |
| Results on the real dataset | planned |

## Data

The project uses the public
[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset (ULB).
Download it from Kaggle and save it as `data/creditcard.csv`. It is larger than GitHub allows, so it is
never committed.

Without the file you can make synthetic data with the same columns. Results on synthetic data only show
that the code works. They say nothing about real fraud.

## Run it on Windows

You need Python 3.12 or newer. In PowerShell, inside this folder:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

fraudlens make-synthetic
fraudlens describe data\synthetic.csv
fraudlens train data\synthetic.csv --source synthetic
```

## Test it

```powershell
pytest
ruff check .
mypy
```

## Why the split is by time

The model learns from the oldest 60% of the payments, is tuned on the next 20% and is judged on the
newest 20%. A random split would let it learn from payments made after the ones it is tested on.

## How a model is trained and chosen

1. Four candidates learn from the oldest part: logistic regression and boosted trees, each with and
   without extra weight on the rare frauds.
2. The best **PR-AUC** on the validation part wins. Accuracy is not used, because "never fraud" is about
   99.8% accurate and catches nothing.
3. The threshold is the one with the lowest cost on the validation part. A missed fraud costs its amount
   plus a fee of 15, a blocked good payment costs 5. These are assumptions; change them with
   `--missed-fraud-fee` and `--false-alarm-cost`.
4. The test part is used once, at the end. The result comes with a 95% interval, because there are few
   frauds in it.

The model is saved in `models/<name>-<start of the data hash>/` with its metadata. It is refused later if
the file was changed or if another scikit-learn version is installed. Load only models you trained
yourself: a joblib file can run code while it loads.

## Results

Synthetic data only (`fraudlens make-synthetic` with its defaults, 100,000 rows, 208 frauds). The fraud
pattern was written by hand, so these numbers show that the steps work and nothing about real fraud.

| | Validation PR-AUC |
|---|---|
| Logistic regression (chosen) | 0.492 |
| Logistic regression, balanced | 0.412 |
| Boosted trees | 0.349 |
| Boosted trees, balanced | 0.285 |

Test part, 32 frauds: PR-AUC 0.511 (95% interval 0.323 to 0.698), 13 frauds caught, 19 missed, 3 good
payments blocked, cost 2,220 instead of 3,324 without a model.
