# FraudLens

Finds suspicious card payments and says **why** each one was flagged, in plain words.

On the public card fraud dataset it caught 60 of 74 frauds in the newest 20% of the payments, with a PR-AUC of
0.790. See [Results](#results) for the price of that and the limits.

- Checks the data and splits it by time, so the model is judged on later payments
- Compares four models and picks the threshold with the lowest cost
- Explains every flag with its top 3 reasons (SHAP values)
- Answers through an HTTP API and shows the trade-off on a dashboard

## Data

The project uses the public
[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset (ULB).
Download it from Kaggle and save it as `data/creditcard.csv`. It is larger than GitHub allows, so it is
never committed.

Without the file you can make synthetic data with the same columns:
`fraudlens make-synthetic`, then `fraudlens train data\synthetic.csv --source synthetic`. Results on synthetic data only show
that the code works. They say nothing about real fraud.

## Start it with one click (Windows)

Double-click `START_FRAUDLENS.bat`. The first start creates `.venv`, installs the packages (internet needed) and
trains a model if there is none in `models/`. Then the dashboard opens in the browser. Later starts take a few
seconds. Close the window to stop it.

You need Python 3.12 or newer from <https://www.python.org/downloads/>.

## Run it by hand

You need Python 3.12 or newer. In PowerShell, inside this folder:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

fraudlens describe data\creditcard.csv
fraudlens train data\creditcard.csv --source real
# use the folder name that train printed
fraudlens explain models\boosted-trees-balanced-76274b691b16 data\creditcard.csv --top 3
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
FLAG  score 0.999  (it really was: fraud)
  - The anonymised signal V14 (-14.27) is lower than about 99% of genuine payments.
  - The anonymised signal V17 (-6.63) is lower than about 99% of genuine payments.
  - The anonymised signal V4 (6.50) is higher than almost all genuine payments.
```

The dataset hides what V1 to V28 mean, so the text says so instead of guessing. The SHAP code is written by
hand in `explain.py`. Tests check that the shares add up to the exact model score, and that the tree version
equals the textbook Shapley formula. The chosen model
has 150 trees with 2,316 leaves.

A reason describes what the *model* used. It is not proof of fraud and not a cause.

## Scoring API

```powershell
fraudlens serve models\boosted-trees-balanced-76274b691b16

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

Measured with 1,000 requests one after another on the build machine, score and reasons together: p50 44 ms,
p95 50 ms, p99 61 ms with the chosen boosted trees. A logistic model answered in 3.5 ms (p50), because its
explanation is one multiplication.

### Dashboard

Open <http://127.0.0.1:8000> while the server runs. Move the threshold or change the two costs, and see
precision, recall and total cost change. The validation part is where a threshold is chosen. The test part
is only there to check the choice: picking the threshold that looks best on the test part would be cheating.

The API has **no login and no HTTPS**. It listens only on your own computer. Do not open it to a network
without a gateway in front that adds both.

## Results

Real dataset: 284,807 payments, 1,081 exact copies removed, 473 frauds left in 283,726 payments (0.167%).
SHA-256 of the file: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.

| | PR-AUC on the validation part (57 frauds) |
|---|---|
| Boosted trees, balanced (chosen) | 0.767 |
| Logistic regression, balanced | 0.760 |
| Boosted trees | 0.744 |
| Logistic regression | 0.630 |

The newest 20% (56,746 payments, 74 frauds), used once at the end:

| | |
|---|---|
| PR-AUC | **0.790** (95% interval 0.711 to 0.867; guessing gives about 0.001) |
| Recall | 81.1%: 60 frauds caught, 14 missed |
| Precision | 40.3%: 89 good payments blocked |
| Cost | 3,046 instead of 8,838 without a model |

How to read this:

- **Three of five flags are wrong.** That follows from the assumed costs: blocking a good payment costs 5, so
  many false alarms are cheaper than one missed fraud. Higher costs for a false alarm give fewer of them.
- **The two best models are almost equal.** With 57 frauds, a difference of 0.007 can be luck.
- After the fact, a higher threshold would have been cheaper on the test part (2,753). It was not used, because
  choosing on the test part would make the result worthless.

## Known limits

- Two days of payments from one source. Nothing shows how well the model does a month later.
- The people who published the data made V1 to V28 with PCA, possibly from all rows at once. Then a little
  information about later payments is already inside the columns.
- Each payment is judged alone, because the data has no customer number.
- The score ranks payments. It is not a calibrated probability.
- The costs are assumptions, not figures from a real business.
- No login, HTTPS, retraining or watch for drift.
