"""Detection metrics: sample-level P/R/F1, event recall, detection delay, false-alarm rate."""
import numpy as np


def segments(label):
    d = np.diff(np.r_[0, label, 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def evaluate(label, result, window):
    label, mask, flags = np.asarray(label), result["mask"], result["flags"]
    tp = int(((mask == 1) & (label == 1)).sum())
    fp = int(((mask == 1) & (label == 0)).sum())
    fn = int(((mask == 0) & (label == 1)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    alert_times = np.where(flags)[0] + window - 1   # a window alerts when its last sample arrives
    events = []
    for s, e in segments(label):
        hits = alert_times[(alert_times >= s) & (alert_times < e + window)]
        events.append({"start": int(s), "end": int(e), "detected": bool(len(hits)),
                       "delay": int(hits[0] - s) if len(hits) else None})
    normal = label == 0
    return {"precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3),
            "event_recall": round(sum(e["detected"] for e in events) / len(events), 3),
            "false_alarm_rate": round(float(mask[normal].mean()), 4), "events": events}
