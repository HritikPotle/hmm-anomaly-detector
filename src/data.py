"""Simulated machine-sensor data: a hidden machine mode (idle / normal / high load)
drives vibration and temperature. Anomalies of four kinds are injected into the test stream."""
import numpy as np
import pandas as pd
from src.config import DATA_DIR, SEED

MODES = {  # (vibration mean, temperature mean, vibration std, temperature std)
    "idle": (0.3, 40.0, 0.05, 1.0),
    "normal": (1.0, 60.0, 0.10, 1.5),
    "high_load": (1.8, 75.0, 0.15, 2.0),
}
TRANSITIONS = np.array([[0.97, 0.03, 0.00],
                        [0.02, 0.96, 0.02],
                        [0.00, 0.04, 0.96]])


def simulate_normal(n: int, rng: np.random.Generator) -> pd.DataFrame:
    state, rows = 1, []
    for _ in range(n):
        state = rng.choice(3, p=TRANSITIONS[state])
        mv, mt, sv, st = list(MODES.values())[state]
        rows.append((rng.normal(mv, sv), rng.normal(mt, st)))
    return pd.DataFrame(rows, columns=["vibration", "temperature"])


def inject_anomalies(df: pd.DataFrame, rng: np.random.Generator):
    """Return (df, label, type) with 4 anomaly segments of different kinds."""
    df = df.copy()
    label = np.zeros(len(df), int)
    kind = np.array([""] * len(df), dtype=object)
    n = len(df)
    plan = [("vibration spike", int(.15 * n), 20), ("temperature drift", int(.38 * n), 70),
            ("stuck sensor", int(.60 * n), 50), ("noise burst", int(.82 * n), 45)]
    for name, s, length in plan:
        e = s + length
        if name == "vibration spike":
            df.loc[s:e - 1, "vibration"] += rng.uniform(1.5, 2.5, length)
        elif name == "temperature drift":
            df.loc[s:e - 1, "temperature"] += np.linspace(0, 22, length)
        elif name == "stuck sensor":
            df.loc[s:e - 1, "vibration"] = 0.0
        else:
            df.loc[s:e - 1, ["vibration", "temperature"]] += rng.normal(0, [0.5, 6.0], (length, 2))
        label[s:e], kind[s:e] = 1, name
    return df, label, kind


def make_datasets(n_train=4000, n_test=3000, save=True):
    rng = np.random.default_rng(SEED)
    train = simulate_normal(n_train, rng)
    test, label, kind = inject_anomalies(simulate_normal(n_test, rng), rng)
    test["is_anomaly"], test["anomaly_type"] = label, kind
    if save:
        DATA_DIR.mkdir(exist_ok=True)
        train.to_csv(DATA_DIR / "normal_train.csv", index_label="t")
        test.to_csv(DATA_DIR / "test_stream.csv", index_label="t")
    return train, test
