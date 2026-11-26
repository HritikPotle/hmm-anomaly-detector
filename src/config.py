"""Central configuration."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, REPORT_DIR, MODEL_DIR = ROOT / "data", ROOT / "reports", ROOT / "models"
FEATURES = ["vibration", "temperature"]

SEED = 42
STATE_RANGE = range(1, 7)      # candidate numbers of hidden states
N_RESTARTS = 3                 # EM restarts per candidate (avoids bad local optima)
COV_TYPE = "diag"

WINDOW = 30                    # samples per sliding window
THRESHOLD_PERCENTILE = 0.5     # windows scoring below this percentile of normal data are anomalies
CALIBRATION_FRACTION = 0.2     # last 20% of normal data is held out to set the threshold
VOTE_FRACTION = 0.5            # a sample is anomalous if >=50% of windows covering it are flagged
