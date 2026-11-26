"""HMM training and BIC-based model selection."""
import numpy as np
from hmmlearn.hmm import GaussianHMM
from src.config import COV_TYPE, N_RESTARTS, SEED, STATE_RANGE


class Scaler:
    """Z-score scaling fitted on normal data only."""
    def fit(self, X):
        self.mean, self.std = X.mean(0), X.std(0) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mean) / self.std


def n_free_params(k: int, d: int) -> int:
    """Start probs + transitions + means + diagonal variances."""
    return (k - 1) + k * (k - 1) + k * d + k * d


def fit_hmm(X, k, restarts=N_RESTARTS, seed=SEED):
    """Best of several EM restarts (highest log-likelihood)."""
    best, best_ll = None, -np.inf
    for r in range(restarts):
        m = GaussianHMM(n_components=k, covariance_type=COV_TYPE, n_iter=100,
                        random_state=seed + r).fit(X)
        ll = m.score(X)
        if ll > best_ll:
            best, best_ll = m, ll
    return best


def select_model(X, state_range=STATE_RANGE):
    """Fit each candidate and score it with BIC (lower = better)."""
    T, d = X.shape
    rows, models = [], {}
    for k in state_range:
        m = fit_hmm(X, k)
        ll = m.score(X)
        p = n_free_params(k, d)
        rows.append({"n_states": k, "log_likelihood": ll, "n_params": p,
                     "BIC": p * np.log(T) - 2 * ll, "AIC": 2 * p - 2 * ll})
        models[k] = m
    best_k = min(rows, key=lambda r: r["BIC"])["n_states"]
    return models[best_k], best_k, rows
