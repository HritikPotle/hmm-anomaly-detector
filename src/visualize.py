"""Plots: anomaly overlay and model-selection curve."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.config import FEATURES, REPORT_DIR
from src.evaluate import segments


def plot_detection(df, label, result, threshold, window, path=REPORT_DIR / "anomaly_detection.png"):
    fig, ax = plt.subplots(3, 1, figsize=(14, 8.5), sharex=True,
                           gridspec_kw={"height_ratios": [2, 2, 1.3]})
    for a, col in zip(ax[:2], FEATURES):
        a.plot(df[col].values, lw=.7, color="#1f4e79")
        for i, (s, e) in enumerate(segments(result["mask"])):
            a.axvspan(s, e, color="red", alpha=.25, label="detected anomaly" if i == 0 else None)
        for i, (s, e) in enumerate(segments(label)):
            a.axvspan(s, e, ymin=0, ymax=.05, color="black", label="true anomaly" if i == 0 else None)
        a.set_ylabel(col); a.legend(loc="upper right", fontsize=8)
    t = np.arange(len(result["scores"])) + window - 1
    ax[2].plot(t, result["scores"], lw=.7, color="#444")
    ax[2].axhline(threshold, color="red", ls="--", label=f"threshold = {threshold:.2f}")
    ax[2].set(ylabel="window log-lik", xlabel="time step"); ax[2].legend(fontsize=8)
    ax[0].set_title("HMM anomaly detection: raw sensor streams with detected anomaly regions")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def plot_selection(rows, best_k, path=REPORT_DIR / "model_selection.png"):
    ks = [r["n_states"] for r in rows]
    plt.figure(figsize=(6, 4))
    plt.plot(ks, [r["BIC"] for r in rows], "o-", label="BIC")
    plt.plot(ks, [r["AIC"] for r in rows], "s--", label="AIC", alpha=.6)
    plt.axvline(best_k, color="red", ls=":", label=f"chosen K = {best_k}")
    plt.xlabel("hidden states"); plt.ylabel("criterion (lower is better)"); plt.legend()
    plt.title("Model selection"); plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()
