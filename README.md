# FraudLens

Finds suspicious card payments and says **why** each one was flagged, in plain words.

## Status

| Step | State |
|---|---|
| Load, check, hash and split the data by time | done |
| Train, compare and save models | done |
| Explain a flag with its top 3 reasons | done |
| Scoring API | done |
| Dashboard of precision, recall and cost | done |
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
# use the folder name that train printed
fraudlens explain models\logistic-7c6b35b576e0 data\synthetic.csv --top 3
```

## Test it

```powershell
pytest
ruff check .
mypy
node --test tests/test_calculations.mjs   # optional, needs Node.js 20 or newer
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

## How a flag is explained

Every score is split into **SHAP values**: how much each feature pushed it up or down. The three strongest
pushes towards fraud become sentences, for example:

```
FLAG  score 0.993
  - The anonymised signal V17 (-3.67) is lower than about 99% of genuine payments.
  - The anonymised signal V14 (-3.23) is lower than about 99% of genuine payments.
  - The anonymised signal V11 (4.22) is higher than almost all genuine payments.
```

The dataset hides what V1 to V28 mean, so the text says so instead of guessing. The SHAP code is written by
hand in `explain.py`. Tests check that the shares add up to the exact model score, and that the tree version
equals the textbook Shapley formula. For the boosted trees (150 trees, 2,368 leaves) one explanation took
about 32 ms on the build machine.

A reason describes what the *model* used. It is not proof of fraud and not a cause.

## Scoring API

```powershell
fraudlens serve models\logistic-7c6b35b576e0

# in a second PowerShell window, in the same folder
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/score `
  -ContentType "application/json" -InFile examples\payment.json | ConvertTo-Json -Depth 4
```

| Request | Answer |
|---|---|
| `POST /v1/score` | score, threshold, flagged or not, top 3 reasons, model version |
| `GET /v1/model` | which model runs, the hash of its data and its test results |
| `GET /v1/thresholds` | caught frauds, false alarms and lost money at each threshold |
| `GET /health` | `{"status": "ok"}` |

Wrong input gets status 422 and the name of every wrong field. A body over 16 KB gets 413. Text, missing
or misspelled fields, `NaN` and infinite numbers are refused.

Measured with 1,000 requests one after another on the build machine (logistic model): p50 3.5 ms,
p95 4.0 ms, p99 4.7 ms.

### Dashboard

Open <http://127.0.0.1:8000> while the server runs. Move the threshold or change the two costs, and see
precision, recall and total cost change. The validation part is where a threshold is chosen. The test part
is only there to check the choice: picking the threshold that looks best on the test part would be cheating.

The API has **no login and no HTTPS**. It listens only on your own computer. Do not open it to a network
without a gateway in front that adds both.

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
