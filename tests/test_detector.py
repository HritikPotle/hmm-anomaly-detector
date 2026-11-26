import numpy as np
import pytest
from src import config as C
from src.data import make_datasets
from src.detector import AnomalyDetector, calibrate_threshold
from src.model import Scaler, select_model


@pytest.fixture(scope="module")
def fitted():
    train, test = make_datasets(2000, 1200, save=False)
    X = train[C.FEATURES].values
    scaler = Scaler().fit(X[:1600])
    model, k, _ = select_model(scaler.transform(X[:1600]), range(2, 5))
    thr = calibrate_threshold(model, scaler, X[1600:])
    return AnomalyDetector(model, scaler, thr), test


def test_data_shapes():
    train, test = make_datasets(500, 400, save=False)
    assert list(train.columns) == C.FEATURES and test["is_anomaly"].sum() > 0


def test_detects_injected_anomaly(fitted):
    det, test = fitted
    res = det.detect(test[C.FEATURES].values)
    hit = res["mask"][test["is_anomaly"].values == 1].mean()
    assert hit > 0.3


def test_streaming_matches_batch(fitted):
    det, test = fitted
    X = test[C.FEATURES].values[:80]
    batch = det.window_scores(X)
    s = det.stream()
    out = [r[0] for r in (s.update(x) for x in X) if r]
    assert np.allclose(batch, out)
