import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score
from src.config import ARTIFACTS_DIR, DATA_DIR, DEFAULT_CONTAMINATION, RANDOM_SEED
from src.features import build_features


def run_detector(
    input_path=DATA_DIR / "transactions.csv",
    output_path=ARTIFACTS_DIR / "anomalies.csv",
    contamination=DEFAULT_CONTAMINATION,
):
    df = pd.read_csv(input_path)
    enriched, X = build_features(df)

    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=RANDOM_SEED,
    )
    preds = model.fit_predict(X)
    enriched["predicted_anomaly"] = (preds == -1).astype(int)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    flagged = enriched[enriched["predicted_anomaly"] == 1]
    flagged.to_csv(output_path, index=False)

    if "is_anomaly" in enriched.columns:
        prec = precision_score(enriched["is_anomaly"], enriched["predicted_anomaly"], zero_division=0)
        rec = recall_score(enriched["is_anomaly"], enriched["predicted_anomaly"], zero_division=0)
        print(f"Flagged {len(flagged)} anomalies -> {output_path}")
        print(f"Precision: {prec:.2%} | Recall: {rec:.2%}")
    return enriched


if __name__ == "__main__":
    run_detector()
