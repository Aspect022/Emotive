"""
src/digital_twin/markov.py
Engagement-state Markov chain for the twin.

Each 4-s trial gets a discrete state from its frontal engagement index beta/(alpha+theta):
    0 = low, 1 = medium, 2 = high       (cut-points = cohort terciles, training data only)

Transitions are counted only between trials that are back-to-back in time (<= max_gap s
apart), so dropped artifact trials and breaks between activities do not create false jumps.

A participant's transition matrix is a hierarchical (Dirichlet-multinomial) estimate:
    T_p[i, :] = (counts_p[i, :] + kappa * T_pop[i, :]) / (n_p[i] + kappa)
so a participant with few transitions stays close to the cohort and one with many is
described by their own dynamics. kappa is chosen by held-out log-likelihood.
"""
from __future__ import annotations

import numpy as np

STATES = ["low", "medium", "high"]
S = len(STATES)


def cutpoints(values: np.ndarray) -> np.ndarray:
    return np.quantile(values, [1 / 3, 2 / 3])


def discretise(values: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    return np.searchsorted(cuts, values, side="right")


def transitions(states: np.ndarray, times: np.ndarray, max_gap: float = 4.5) -> np.ndarray:
    """Return (n, 2) array of (from, to) pairs for consecutive trials."""
    keep = np.diff(times) <= max_gap
    return np.stack([states[:-1][keep], states[1:][keep]], 1)


def count_matrix(pairs: np.ndarray) -> np.ndarray:
    C = np.zeros((S, S))
    for a, b in pairs:
        C[a, b] += 1
    return C


def normalise(C: np.ndarray, prior: np.ndarray | None = None, kappa: float = 0.0) -> np.ndarray:
    prior = np.full((S, S), 1 / S) if prior is None else prior
    num = C + kappa * prior + 1e-9
    return num / num.sum(1, keepdims=True)


def stationary(T: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(T.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    pi = np.abs(pi)
    return pi / pi.sum()


def dwell_seconds(T: np.ndarray, step_s: float = 4.0) -> np.ndarray:
    """Expected time spent in a state once entered: step / (1 - T_ii)."""
    return step_s / np.clip(1 - np.diag(T), 1e-6, None)


def forecast(T: np.ndarray, start: np.ndarray, n_steps: int) -> np.ndarray:
    """State distribution for the next n_steps trials (n_steps+1, S)."""
    out = [start]
    for _ in range(n_steps):
        out.append(out[-1] @ T)
    return np.array(out)


def pair_log_loss(T: np.ndarray, pairs: np.ndarray) -> float:
    if len(pairs) == 0:
        return float("nan")
    return float(-np.mean(np.log(T[pairs[:, 0], pairs[:, 1]])))
