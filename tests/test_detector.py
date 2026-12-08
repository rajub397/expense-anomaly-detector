from src.data_generator import generate_transactions
from src.detector import run_detector


def test_end_to_end_detection(tmp_path):
    csv_file = tmp_path / "transactions.csv"
    out_file = tmp_path / "anomalies.csv"
    df = generate_transactions(n_normal=300, n_anomalies=10, seed=42)
    df.to_csv(csv_file, index=False)

    res = run_detector(input_path=csv_file, output_path=out_file, contamination=0.035)
    assert out_file.exists()
    assert res["predicted_anomaly"].sum() > 0
