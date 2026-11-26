"""Simulate a live sensor feed and print alerts as they happen:  python -m src.stream_demo"""
import joblib
import pandas as pd
from src import config as C


def main():
    art = joblib.load(C.MODEL_DIR / "hmm_detector.joblib")
    from src.detector import AnomalyDetector
    det = AnomalyDetector(art["model"], art["scaler"], art["threshold"], art["window"])
    stream, in_alarm = det.stream(), False
    for t, row in pd.read_csv(C.DATA_DIR / "test_stream.csv").iterrows():
        out = stream.update(row[C.FEATURES].values.astype(float))
        if out and out[1] != in_alarm:
            in_alarm = out[1]
            print(f"t={t:5d}  {'ALERT: anomaly started' if in_alarm else 'cleared'}  (score {out[0]:.2f})")


if __name__ == "__main__":
    main()
