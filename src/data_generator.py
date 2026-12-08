import numpy as np
import pandas as pd
from src.config import CATEGORIES, DATA_DIR, MERCHANTS_BY_CATEGORY, RANDOM_SEED


def generate_transactions(n_normal=1200, n_anomalies=36, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    start_date = pd.Timestamp("2026-01-01")

    category_avg = {
        "Groceries": (45, 15),
        "Dining": (30, 12),
        "Transport": (20, 8),
        "Utilities": (90, 20),
        "Shopping": (70, 30),
        "Entertainment": (35, 15),
        "Healthcare": (60, 25),
    }

    rows = []
    for i in range(1, n_normal + 1):
        cat = str(rng.choice(CATEGORIES))
        mean, std = category_avg[cat]
        amount = round(max(5.0, float(rng.normal(mean, std))), 2)
        hour = int(rng.integers(8, 22))
        ts = start_date + pd.Timedelta(days=int(rng.integers(0, 180)), hours=hour, minutes=int(rng.integers(0, 60)))

        rows.append({
            "transaction_id": f"TXN-{i:05d}",
            "timestamp": ts,
            "category": cat,
            "merchant": str(rng.choice(MERCHANTS_BY_CATEGORY[cat])),
            "amount": amount,
            "is_anomaly": 0,
        })

    for j in range(1, n_anomalies + 1):
        cat = str(rng.choice(["Shopping", "Dining", "Entertainment"]))
        amount = round(float(rng.uniform(400, 1500)), 2)
        hour = int(rng.choice([1, 2, 3, 14, 20]))
        ts = start_date + pd.Timedelta(days=int(rng.integers(0, 180)), hours=hour, minutes=int(rng.integers(0, 60)))

        rows.append({
            "transaction_id": f"TXN-{n_normal + j:05d}",
            "timestamp": ts,
            "category": cat,
            "merchant": str(rng.choice(MERCHANTS_BY_CATEGORY[cat])),
            "amount": amount,
            "is_anomaly": 1,
        })

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_file = DATA_DIR / "transactions.csv"
    df = generate_transactions()
    df.to_csv(out_file, index=False)
    print(f"Generated {len(df)} rows ({df['is_anomaly'].sum()} anomalies) -> {out_file}")
