import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from src.config import DATA_DIR, RANDOM_SEED
from src.features import build_features


def evaluate_thresholds(
    input_path=DATA_DIR / "transactions.csv",
    thresholds=(0.02, 0.03, 0.05),
) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    _, X = build_features(df)
    y_true = df["is_anomaly"]

    rows = []
    for c in thresholds:
        model = IsolationForest(
            n_estimators=150,
            contamination=c,
            random_state=RANDOM_SEED,
        )
        preds = (model.fit_predict(X) == -1).astype(int)
        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        rows.append(
            {
                "contamination": c,
                "flagged": int(preds.sum()),
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2),
                "f1_score": round(f1 * 100, 2),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = evaluate_thresholds()
    print(results.to_string(index=False))
