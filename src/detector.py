"""Sliding-window anomaly detection on top of a trained HMM."""
from collections import deque
import numpy as np
from src.config import VOTE_FRACTION, WINDOW


class AnomalyDetector:
    def __init__(self, model, scaler, threshold, window=WINDOW):
        self.model, self.scaler, self.threshold, self.window = model, scaler, threshold, window

    def score_window(self, w) -> float:
        """Average per-sample log-likelihood (comparable across window sizes)."""
        return self.model.score(self.scaler.transform(np.asarray(w))) / len(w)

    def window_scores(self, X) -> np.ndarray:
        X = np.asarray(X)
        return np.array([self.score_window(X[i:i + self.window])
                         for i in range(len(X) - self.window + 1)])

    def detect(self, X) -> dict:
        """Batch detection. mask[t]=1 if >= VOTE_FRACTION of windows covering t are flagged."""
        scores = self.window_scores(X)
        flags = scores < self.threshold
        votes, cover = np.zeros(len(X)), np.zeros(len(X))
        for i, f in enumerate(flags):
            votes[i:i + self.window] += f
            cover[i:i + self.window] += 1
        return {"scores": scores, "flags": flags, "mask": (votes / cover >= VOTE_FRACTION).astype(int)}

    def stream(self):
        return StreamingDetector(self)


class StreamingDetector:
    """Real-time use: feed one reading at a time."""
    def __init__(self, detector: AnomalyDetector):
        self.d, self.buf = detector, deque(maxlen=detector.window)

    def update(self, reading):
        """Returns None until the buffer is full, then (score, is_anomaly)."""
        self.buf.append(reading)
        if len(self.buf) < self.d.window:
            return None
        s = self.d.score_window(list(self.buf))
        return s, bool(s < self.d.threshold)


def calibrate_threshold(model, scaler, X_cal, window=WINDOW, percentile=0.5) -> float:
    """Threshold = low percentile of window scores on held-out NORMAL data."""
    det = AnomalyDetector(model, scaler, -np.inf, window)
    return float(np.percentile(det.window_scores(X_cal), percentile))
