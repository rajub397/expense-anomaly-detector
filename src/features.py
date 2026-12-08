import pandas as pd


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data["hour"] = data["timestamp"].dt.hour
    data["is_late_night"] = data["hour"].between(1, 3).astype(int)

    cat_mean = data.groupby("category")["amount"].transform("mean")
    data["category_avg"] = cat_mean.round(2)
    data["spend_ratio"] = (data["amount"] / cat_mean).round(2)

    feature_cols = ["amount", "spend_ratio", "hour", "is_late_night"]
    return data, data[feature_cols]
