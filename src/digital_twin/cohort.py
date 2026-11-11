"""
src/digital_twin/cohort.py
Cohort-level, data-derived analyses that replace the hand-written XAI values.

task_signatures()       which electrodes / bands change with each task, within person
task_connectivity()     which electrode pairs couple more / less with each task
visit_trends()          do fatigue, engagement and accuracy drift over the visit?

All task effects are computed *within participant* (each person's task mean minus their
own mean over tasks) and then tested across participants with a one-sample t statistic,
so stable individual differences and headset fit do not masquerade as task effects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .data import TASKS, EEG_CH
from .features import BAND_NAMES


def _within_task_effects(values: np.ndarray, trials: pd.DataFrame) -> dict:
    """values (n_trials, ...) -> {task: (mean, t, n)} across participants."""
    per = {}
    for pid, g in trials.groupby("participant_id"):
        means = {t: values[g.index[g.task == t]].mean(0) for t in TASKS if (g.task == t).any()}
        if len(means) < 2:
            continue
        centre = np.mean(list(means.values()), axis=0)
        for t, v in means.items():
            per.setdefault(t, []).append(v - centre)
    out = {}
    for t, arr in per.items():
        arr = np.array(arr)
        m = arr.mean(0)
        sd = arr.std(0, ddof=1) + 1e-12
        out[t] = (m, m / (sd / np.sqrt(len(arr))), len(arr))
    return out


def task_signatures(rel: np.ndarray, trials: pd.DataFrame) -> dict:
    """Log relative band power, within-person task deviation -> {task: {band: {...}}}."""
    eff = _within_task_effects(np.log(rel + 1e-9), trials)
    out = {}
    for t, (m, tstat, n) in eff.items():
        p = 2 * stats.t.sf(np.abs(tstat), n - 1)
        q = _bh(p.ravel()).reshape(p.shape)            # FDR over all bands x channels
        out[t] = {"n": n, "n_fdr05": int((q < 0.05).sum()),
                  "bands": {b: {"mean": m[bi].round(4).tolist(),
                                "t": tstat[bi].round(3).tolist(),
                                "q": q[bi].round(4).tolist()}
                            for bi, b in enumerate(BAND_NAMES)}}
    return out


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    n = len(p)
    order = np.argsort(p)
    adj = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    return out


def task_connectivity(conn: np.ndarray, trials: pd.DataFrame, top: int = 12) -> dict:
    z = np.arctanh(np.clip(conn, -0.999, 0.999))
    eff = _within_task_effects(z, trials)
    iu = np.triu_indices(len(EEG_CH), 1)
    out = {}
    for t, (m, tstat, n) in eff.items():
        tt = tstat[iu]
        q = _bh(2 * stats.t.sf(np.abs(tt), n - 1))
        order = np.argsort(-np.abs(tt))[:top]
        out[t] = {"n": n, "n_fdr05": int((q < 0.05).sum()),
                  "edges": [[EEG_CH[iu[0][k]], EEG_CH[iu[1][k]],
                             round(float(m[iu][k]), 4), round(float(tt[k]), 2),
                             round(float(q[k]), 4)]
                            for k in order]}
    return out


def visit_trends(trials: pd.DataFrame, q: pd.DataFrame, pop) -> dict:
    out = {}
    for f in ("fatigue_raw", "engagement_raw"):
        slopes = []
        for _, g in trials.groupby("participant_id"):
            x = g.visit_time.values / 60
            if np.ptp(x) > 0:
                slopes.append(np.polyfit(x, (g[f] - g[f].mean()) / (g[f].std() + 1e-9), 1)[0])
        slopes = np.array(slopes)
        tt = stats.ttest_1samp(slopes, 0.0)
        out[f.replace("_raw", "")] = {
            "mean_slope_sd_per_min": float(slopes.mean()),
            "sd": float(slopes.std(ddof=1)), "n": int(len(slopes)),
            "t": float(tt.statistic), "p": float(tt.pvalue),
            "n_positive": int((slopes > 0).sum())}

    # accuracy drift: residual against cohort rate for that task x difficulty
    resid = q.correct.values - np.array([pop.rates[(t, lv)] for t, lv in zip(q.task, q.difficulty)])
    slopes = []
    for pid, g in q.assign(resid=resid).groupby("participant_id"):
        x = g.visit_time.values / 60
        if np.ptp(x) > 0:
            slopes.append(np.polyfit(x, g.resid.values, 1)[0])
    slopes = np.array(slopes)
    tt = stats.ttest_1samp(slopes, 0.0)
    out["accuracy"] = {"mean_slope_per_min": float(slopes.mean()), "t": float(tt.statistic),
                       "p": float(tt.pvalue), "n": int(len(slopes))}
    return out


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append([float(p[m].mean()), float(y[m].mean()), int(m.sum())])
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"bins": rows, "ece": float(ece)}
