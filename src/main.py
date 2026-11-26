"""Run the full pipeline:  python -m src.main"""
import json
import joblib
from src import config as C
from src.data import make_datasets
from src.detector import AnomalyDetector, calibrate_threshold
from src.evaluate import evaluate
from src.model import Scaler, select_model
from src.visualize import plot_detection, plot_selection


def main():
    for d in (C.REPORT_DIR, C.MODEL_DIR):
        d.mkdir(exist_ok=True)
    train, test = make_datasets()
    X = train[C.FEATURES].values
    cut = int(len(X) * (1 - C.CALIBRATION_FRACTION))
    X_fit, X_cal = X[:cut], X[cut:]

    scaler = Scaler().fit(X_fit)
    model, k, rows = select_model(scaler.transform(X_fit))
    print("Model selection (BIC):", {r["n_states"]: round(r["BIC"]) for r in rows}, "-> K =", k)

    thr = calibrate_threshold(model, scaler, X_cal, C.WINDOW, C.THRESHOLD_PERCENTILE)
    det = AnomalyDetector(model, scaler, thr)
    result = det.detect(test[C.FEATURES].values)
    metrics = evaluate(test["is_anomaly"].values, result, C.WINDOW)
    print("Threshold:", round(thr, 3))
    print({k_: v for k_, v in metrics.items() if k_ != "events"})
    for e in metrics["events"]:
        print("  event", e)

    plot_detection(test, test["is_anomaly"].values, result, thr, C.WINDOW)
    plot_selection(rows, k)
    joblib.dump({"model": model, "scaler": scaler, "threshold": thr, "window": C.WINDOW},
                C.MODEL_DIR / "hmm_detector.joblib")
    (C.REPORT_DIR / "results.json").write_text(json.dumps(
        {"n_states": k, "threshold": thr, "selection": rows, "metrics": metrics}, indent=2, default=float))


if __name__ == "__main__":
    main()
