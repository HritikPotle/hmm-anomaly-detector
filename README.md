# HMM Anomaly Detector for Machine Sensor Data

Real-time anomaly detection with a **Gaussian-emission Hidden Markov Model** (`hmmlearn`). The HMM learns the *normal* operating modes of a machine and how it moves between them; any sliding window that the model finds unlikely is flagged.

**Author:** <your name>, <your college>

## What makes it different
- **Multi-sensor, multi-mode machine:** vibration + temperature driven by hidden modes (idle / normal / high load), so an HMM is the natural model.
- **Four anomaly types** injected with ground-truth labels: vibration spike, temperature drift, stuck sensor, noise burst. The detector is scored on precision, recall, F1, **event recall and detection delay**.
- **Principled model selection:** BIC/AIC over 1-6 states with multiple EM restarts per candidate.
- **Leak-free threshold:** set from a held-out slice of *normal* data (in-sample likelihood is optimistic and causes false alarms).
- **True streaming mode:** `StreamingDetector.update(reading)` for live feeds, unit-tested to match batch scoring.
- Tests, GitHub Actions CI, saved model.

## Pipeline
1. Simulate normal training data + a test stream with injected anomalies (`src/data.py`, CSVs in `data/`).
2. Standardise (fit on normal data only), fit HMMs for K = 1..6, choose K by **BIC** (`src/model.py`).
3. Score sliding windows (30 samples, stride 1) by average per-sample log-likelihood. Threshold = 0.5th percentile of window scores on held-out normal data (`src/detector.py`).
4. Flag windows below the threshold; a sample is anomalous if at least 50% of the windows covering it are flagged.
5. Evaluate and plot (`src/evaluate.py`, `src/visualize.py`).

## Model selection (number of hidden states)
| States | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| BIC | 18195 | 9775 | **-5416** | -5327 | -5242 | -5137 |

**Chosen: 3 states.** BIC drops sharply up to 3 and then rises again, because extra states add parameters without improving the fit enough. This matches the three physical modes (idle, normal, high load). See `reports/model_selection.png`. Diagonal covariances are used because sensors are independent given the mode, which keeps parameters low.

## Results (reference run; re-run to refresh)
| Precision | Recall | F1 | Event recall | False-alarm rate |
|---|---|---|---|---|
| 0.675 | 1.00 | 0.81 | 4/4 events | 3.2% |

All four anomaly types were detected, with a delay of 1 to 14 samples after onset. Precision is below recall because windows that overlap an anomaly boundary are flagged slightly beyond it. Lowering `THRESHOLD_PERCENTILE` or raising `VOTE_FRACTION` in `src/config.py` trades recall for precision.

![detection](reports/anomaly_detection.png)

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.main                # train, select, detect, evaluate, plot
python -m src.stream_demo         # live-style alerts
pytest -q
```

## Project structure
```
src/config.py     settings          src/data.py      simulator + anomaly injection
src/model.py      HMM + BIC         src/detector.py  windows, threshold, streaming
src/evaluate.py   metrics           src/visualize.py plots
src/main.py       full pipeline     tests/           pytest
```

## Limitations
Data is simulated (replace `data/normal_train.csv` and `data/test_stream.csv` with real sensor logs using the same columns). A single threshold is used for all modes, and slowly drifting anomalies are caught only once they become unlikely under the learned modes.
