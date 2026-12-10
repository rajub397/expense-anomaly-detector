import pandas as pd
from src.features import build_features


def test_build_features_outputs_expected_columns_and_no_nulls():
    sample = pd.DataFrame({
        "transaction_id": ["TXN-1", "TXN-2", "TXN-3", "TXN-4"],
        "timestamp": [
            "2026-10-01 09:00:00",
            "2026-10-01 14:30:00",
            "2026-10-02 02:15:00",
            "2026-10-03 19:45:00",
        ],
        "department": ["Engineering", "Engineering", "Sales", "Sales"],
        "category": ["Cloud", "Cloud", "Travel", "Travel"],
        "vendor": ["AWS", "AWS", "IndiGo", "IndiGo"],
        "amount": [120.0, 135.0, 4800.0, 310.0],
    })

    enriched, X = build_features(sample)

    assert len(enriched) == len(sample)
    assert len(X) == len(sample)
    assert X.isna().sum().sum() == 0
    assert X.shape[1] >= 4
