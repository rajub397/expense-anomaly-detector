# Personal Expense & Transaction Anomaly Detector

![CI](https://github.com/rajub397/expense-anomaly-detector/actions/workflows/ci.yml/badge.svg)

A Python machine learning project that detects unusual transactions in personal expense logs using **Isolation Forest** and **Pandas**.

## About the Project

Labeled fraud or anomaly data is rarely available for personal spending logs. This project identifies unusual expenses without needing labeled training data by looking at spending patterns across categories and transaction times—such as sudden high-value spikes or unusual late-night purchases.

## Pipeline Architecture

```
╭──────────────────────────────╮
│     transactions.csv         │──▶ Sample expense data (date, category, amount)
╰──────────────┬───────────────╯
               ▼
╭──────────────────────────────╮
│    Data Cleaning & Features  │──▶ Category average, spend ratio, hour of day
│          (Pandas)            │
╰──────────────┬───────────────╯
               ▼
╭──────────────────────────────╮
│       Isolation Forest       │──▶ Flags unusual amounts & late-night spending
│        (Scikit-Learn)        │
╰──────────────┬───────────────╯
               ▼
╭──────────────────────────────╮
│   Flagged Expenses & Metrics │──▶ Saves anomalies.csv + prints Precision & Recall
╰──────────────────────────────╯
```

## Synthetic Dataset

Because real personal expense datasets with labeled anomalies are hard to find, `src/data_generator.py` creates a sample dataset (`1,200` normal transactions and `36` injected anomalies across 7 categories) for repeatable testing:

| Column | Type | Description |
| :--- | :--- | :--- |
| `transaction_id` | `string` | Unique ID (`TXN-00001`) |
| `timestamp` | `datetime64` | Transaction date and time |
| `category` | `string` | `Groceries`, `Dining`, `Transport`, `Utilities`, `Shopping`, `Entertainment`, or `Healthcare` |
| `merchant` | `string` | Merchant name mapped to the category |
| `amount` | `float` | Transaction amount (`> 0`) |
| `is_anomaly` | `int` | Ground-truth label (`0` = normal, `1` = anomaly; hidden during model training) |

**Injected anomaly types:**
1. **High-amount spikes:** Purchases between `$400` and `$1,500`, well above typical category averages.
2. **Late-night spending:** Unusual transactions occurring between `01:00 AM` and `03:59 AM`.

## Project Structure

```
expense-anomaly-detector/
├── .github/workflows/ci.yml   # GitHub Actions CI workflow running pytest
├── src/
│   ├── __init__.py
│   ├── config.py              # Categories, merchants, and random seed
│   ├── data_generator.py      # Sample expense data generator
│   ├── features.py            # Category spend ratios and time features
│   └── detector.py            # Isolation Forest
    └── evaluate.py            # Contamination threshold sensitivity benchmark model and Precision/Recall metrics
├── tests/
│   ├── test_ingestion.py      # Pytest checks for row counts and valid amounts
│   └── test_detector.py       # End-to-end Isolation Forest pipeline test
├── .gitignore
├── requirements.txt
└── README.md
```

## Contamination Sensitivity Benchmark

Evaluating `IsolationForest` (`n_estimators=150`) across contamination thresholds on the synthetic dataset (`1,236` transactions, `36` true anomalies):

| Contamination | Flagged | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| `0.02` | 25 | 100.00% | 69.44% | 81.97% |
| `0.03` (default) | 38 | 94.74% | 100.00% | 97.30% |
| `0.05` | 62 | 58.06% | 100.00% | 73.47% |

> **Takeaway:** Setting `contamination=0.03` aligns with the ~2.9% injected anomaly rate, balancing precision and recall without excessive false positives.

## Setup & Usage

```bash
git clone https://github.com/rajub397/expense-anomaly-detector.git
cd expense-anomaly-detector
pip install -r requirements.txt
```

Generate the sample transaction dataset (`data/transactions.csv`) and run anomaly detection:
```bash
python -m src.data_generator
python -m src.detector
python -m src.evaluate
```

Run tests:
```bash
python -m pytest -v
```
