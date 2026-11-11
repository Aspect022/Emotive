"""
src/digital_twin/features.py
Per-trial EEG state features for the twin.

Trials were z-scored per channel when the dataset was built, so absolute power is gone.
Everything here is therefore *relative*: the share of each band in a channel's 1-40 Hz
power, and ratios between bands. Both survive per-channel scaling.

  rel_power   (n, 5 bands, 14 ch)   band power / total 1-40 Hz power
  engagement  beta / (alpha + theta), frontal sites (AF3, AF4, F3, F4)   [Pope et al. 1995]
  fatigue     theta / alpha, all sites                                   [Jap et al. 2009]
  frontal_theta  theta share at AF3, AF4, F3, F4
  posterior_alpha alpha share at O1, O2, P7, P8
  conn        (n, 14, 14) Pearson correlation between channels over the 4-s trial
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

from .data import EEG_CH, FS

BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
         "beta": (13.0, 30.0), "gamma": (30.0, 40.0)}
BAND_NAMES = list(BANDS)
FRONTAL = [EEG_CH.index(c) for c in ("AF3", "AF4", "F3", "F4")]
POSTERIOR = [EEG_CH.index(c) for c in ("O1", "O2", "P7", "P8")]
STATE_FEATURES = ["engagement", "fatigue", "frontal_theta", "posterior_alpha"]


def band_powers(X: np.ndarray, batch: int = 256) -> np.ndarray:
    """X (n, 14, T) -> relative band power (n, 5, 14)."""
    out = np.zeros((len(X), len(BANDS), X.shape[1]), dtype=np.float32)
    for s in range(0, len(X), batch):
        f, p = welch(np.asarray(X[s:s + batch], dtype=np.float64), fs=FS,
                     nperseg=256, noverlap=128, axis=-1)
        total = p[..., (f >= 1) & (f < 40)].sum(-1) + 1e-12
        for bi, (lo, hi) in enumerate(BANDS.values()):
            out[s:s + batch, bi] = p[..., (f >= lo) & (f < hi)].sum(-1) / total
    return out


def state_features(rel: np.ndarray) -> dict[str, np.ndarray]:
    th, al, be = rel[:, 1], rel[:, 2], rel[:, 3]
    eps = 1e-6
    return {
        "engagement": (be[:, FRONTAL] / (al[:, FRONTAL] + th[:, FRONTAL] + eps)).mean(1),
        "fatigue": (th / (al + eps)).mean(1),
        "frontal_theta": th[:, FRONTAL].mean(1),
        "posterior_alpha": al[:, POSTERIOR].mean(1),
    }


def connectivity(X: np.ndarray, batch: int = 512) -> np.ndarray:
    """Pearson correlation matrices (n, 14, 14) of the broadband trial."""
    n, c, _ = X.shape
    out = np.zeros((n, c, c), dtype=np.float32)
    for s in range(0, n, batch):
        x = np.asarray(X[s:s + batch], dtype=np.float64)
        x = x - x.mean(-1, keepdims=True)
        x /= np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12
        out[s:s + batch] = np.einsum("nct,ndt->ncd", x, x)
    return out


def within_subject_z(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Standardise a feature inside each participant (removes stable individual offsets)."""
    out = np.zeros_like(values, dtype=np.float64)
    for g in np.unique(groups):
        m = groups == g
        v = values[m]
        out[m] = (v - v.mean(0)) / (v.std(0) + 1e-9)
    return out
