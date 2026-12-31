# FraudLens

Finds suspicious card payments and says **why** each one was flagged, in plain words.

## Status

| Step | State |
|---|---|
| Load, check, hash and split the data by time | done |
| Train, compare and save models | next |
| Explain a flag with its top 3 reasons | planned |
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
