from src.data_generator import generate_transactions


def test_transaction_generation():
    df = generate_transactions(n_normal=200, n_anomalies=10, seed=42)
    assert len(df) == 210
    assert df["is_anomaly"].sum() == 10
    assert (df["amount"] > 0).all()
