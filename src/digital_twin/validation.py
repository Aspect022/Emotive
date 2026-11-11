"""
src/digital_twin/validation.py
Does the twin predict anything it has not seen?  Four leave-one-participant-out tests.
In every fold, all cohort-level quantities (difficulty thresholds, hyper-parameters,
Markov priors, EEG coefficients, tercile cut-points) are fitted on the other 24 people.

A  Next-answer forecasting   predict each answer before it is revealed, then update.
                             Baselines: cohort rate per task x difficulty, Elo rating.
B  Unseen-task transfer      hide one whole task; predict its score from the others.
C  Engagement dynamics       next-state prediction on the last 30% of the visit.
D  Does EEG add anything?    answer prediction from the twin, with vs without EEG state.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

from . import markov
from .ability import (Population, fit_population, filter_participant, log_loss,
                      predict_population, predict_elo, fit_elo_k, GRID)
from .data import TASKS
from .features import STATE_FEATURES


def _metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return {"log_loss": log_loss(y, p), "brier": float(brier_score_loss(y, p)),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
            "n": int(len(y))}


def _paired_bootstrap(per_p: dict[str, tuple], a: str, b: str, n_boot=2000, seed=0) -> dict:
    """Participant-level bootstrap of log-loss(a) - log-loss(b). Negative favours a."""
    rng = np.random.default_rng(seed)
    pids = list(per_p)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(pids, len(pids))
        y = np.concatenate([per_p[p]["y"] for p in pick])
        diffs.append(log_loss(y, np.concatenate([per_p[p][a] for p in pick]))
                     - log_loss(y, np.concatenate([per_p[p][b] for p in pick])))
    diffs = np.array(diffs)
    return {"mean": float(diffs.mean()), "ci95": np.percentile(diffs, [2.5, 97.5]).tolist(),
            "p_a_better": float((diffs < 0).mean())}


# ─────────────────────────────────────────────────────────────────────────────
def protocol_a(q: pd.DataFrame, verbose=True) -> dict:
    per_p, chosen, fitted = {}, [], {}
    g_only = {**GRID, "sd": [0.0]}
    for i, (pid, test) in enumerate(q.groupby("participant_id", sort=False)):
        train = q[q.participant_id != pid]
        pop, _ = fit_population(train)
        pop_g, _ = fit_population(train, g_only)
        k = fit_elo_k(pop, train)
        chosen.append((pop.sg, pop.sd, pop.drift, k))
        fitted[pid] = (pop, k)
        per_p[pid] = {
            "y": test.correct.values,
            "half": (test.order.values >= test.n_in_visit.values / 2),
            "population": predict_population(pop, test),
            "elo": predict_elo(pop, test, k),
            "twin_general": filter_participant(pop_g, test)[1],
            "twin": filter_participant(pop, test)[1],
        }
        if verbose:
            print(f"    [A] fold {i + 1:2d}/25  sg={pop.sg} sd={pop.sd} drift={pop.drift} elo_k={k}")
    models = ["population", "elo", "twin_general", "twin"]
    y = np.concatenate([v["y"] for v in per_p.values()])
    half = np.concatenate([v["half"] for v in per_p.values()])
    res = {"all": {}, "second_half": {}, "per_participant": per_p, "chosen": chosen,
           "fitted": fitted}
    for mname in models:
        p = np.concatenate([v[mname] for v in per_p.values()])
        res["all"][mname] = _metrics(y, p)
        res["second_half"][mname] = _metrics(y[half], p[half])
    res["twin_vs_population"] = _paired_bootstrap(per_p, "twin", "population")
    res["twin_vs_elo"] = _paired_bootstrap(per_p, "twin", "elo")
    return res


# ─────────────────────────────────────────────────────────────────────────────
def protocol_b(q: pd.DataFrame, fitted: dict | None = None, verbose=True) -> dict:
    """`fitted` = protocol A's per-fold (population, elo_k), reused to avoid refitting."""
    rows = []
    for pid, test in q.groupby("participant_id", sort=False):
        if fitted and pid in fitted:
            pop, k = fitted[pid]
        else:
            train = q[q.participant_id != pid]
            pop, _ = fit_population(train)
            k = fit_elo_k(pop, train)
        for t in test.task.unique():
            held, seen = test[test.task == t], test[test.task != t]
            if seen.empty:
                continue
            st, _ = filter_participant(pop, seen)
            # Elo rating after the seen tasks
            r = 0.0
            for tt, lv, y in zip(seen.task, seen.difficulty, seen.correct):
                base = np.log(pop.rates[(tt, lv)] / (1 - pop.rates[(tt, lv)]))
                r += k * (y - 1 / (1 + np.exp(-(base + r))))
            elo = sum(1 / (1 + np.exp(-(np.log(pop.rates[(t, lv)] / (1 - pop.rates[(t, lv)])) + r)))
                      for lv in held.difficulty)
            n = len(held)
            rows.append({
                "participant_id": pid, "task": t, "n": n,
                "actual": held.correct.sum() / n * 10,
                "population": predict_population(pop, held).sum() / n * 10,
                "elo": elo / n * 10,
                "twin": sum(st.predict(t, lv) for lv in held.difficulty) / n * 10,
            })
    df = pd.DataFrame(rows)
    out = {"n_pairs": int(len(df)), "table": df}
    for mname in ("population", "elo", "twin"):
        err = (df[mname] - df.actual).abs()
        out[mname] = {"mae": float(err.mean()),
                      "corr": float(np.corrcoef(df[mname], df.actual)[0, 1])}
    rng = np.random.default_rng(1)
    d = ((df.twin - df.actual).abs() - (df.population - df.actual).abs()).values
    boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    out["twin_minus_population_mae"] = {"mean": float(d.mean()),
                                        "ci95": np.percentile(boots, [2.5, 97.5]).tolist()}
    if verbose:
        print(f"    [B] {len(df)} participant-task pairs")
    return out


# ─────────────────────────────────────────────────────────────────────────────
def _split_pairs(tr: pd.DataFrame, cuts, frac=0.7):
    states = markov.discretise(tr.engagement_raw.values, cuts)
    times = tr.visit_time.values
    cut = int(len(states) * frac)
    return (markov.transitions(states[:cut], times[:cut]),
            markov.transitions(states[cut:], times[cut:]))


def protocol_c(trials: pd.DataFrame, kappas=(0.5, 2, 5, 10, 20, 50, 1e6), verbose=True) -> dict:
    per = []
    by_p = {pid: g for pid, g in trials.groupby("participant_id", sort=False)}
    for pid, test in by_p.items():
        train = trials[trials.participant_id != pid]
        cuts = markov.cutpoints(train.engagement_raw.values)
        tr_pairs = {p: _split_pairs(g, cuts) for p, g in by_p.items() if p != pid}
        all_pairs = np.concatenate([np.concatenate([a, b]) for a, b in tr_pairs.values()])
        T_pop = markov.normalise(markov.count_matrix(all_pairs), kappa=1.0)

        def held_ll(kappa):
            ls = [markov.pair_log_loss(markov.normalise(markov.count_matrix(a), T_pop, kappa), b)
                  for a, b in tr_pairs.values() if len(b)]
            return np.nanmean(ls)
        kappa = min(kappas, key=held_ll)

        fit, ev = _split_pairs(test, cuts)
        if len(ev) == 0:
            continue
        pi = markov.stationary(T_pop)
        T_p = markov.normalise(markov.count_matrix(fit), T_pop, kappa)
        per.append({
            "participant_id": pid, "kappa": kappa, "n_eval": len(ev),
            "marginal": float(-np.mean(np.log(pi[ev[:, 1]]))),
            "population": markov.pair_log_loss(T_pop, ev),
            "personal": markov.pair_log_loss(T_p, ev),
            "acc_population": float(np.mean(T_pop[ev[:, 0]].argmax(1) == ev[:, 1])),
            "acc_personal": float(np.mean(T_p[ev[:, 0]].argmax(1) == ev[:, 1])),
            "acc_marginal": float(np.mean(pi.argmax() == ev[:, 1])),
        })
    df = pd.DataFrame(per)
    w = df.n_eval / df.n_eval.sum()
    out = {"table": df}
    for c in ("marginal", "population", "personal", "acc_marginal", "acc_population", "acc_personal"):
        out[c] = float((df[c] * w).sum())
    out["kappa_median"] = float(df.kappa.median())
    if verbose:
        print(f"    [C] {len(df)} participants, median kappa={out['kappa_median']}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
def question_eeg(q: pd.DataFrame, trials: pd.DataFrame) -> np.ndarray:
    """Mean within-subject-z EEG state over the trials recorded during each question."""
    feats = trials.groupby(["session_id", "q_index"])[STATE_FEATURES].mean()
    key = pd.MultiIndex.from_arrays([q.session_id, q.q_index])
    E = feats.reindex(key).values
    has = ~np.isnan(E).any(1)
    E = np.nan_to_num(E)
    return np.column_stack([E, has.astype(float)])


def protocol_d(q: pd.DataFrame, trials: pd.DataFrame, a_result: dict, verbose=True) -> dict:
    """Recalibrated twin vs. recalibrated twin + EEG state, both fitted on training folds."""
    E = question_eeg(q, trials)
    per_p = a_result["per_participant"]
    zs = {pid: ndtri(np.clip(v["twin"], 1e-6, 1 - 1e-6)) for pid, v in per_p.items()}
    pos = {pid: np.where(q.participant_id.values == pid)[0] for pid in per_p}
    out_p, coefs = {}, []
    for pid in per_p:
        tr_ids = [p for p in per_p if p != pid]
        Xtr = np.concatenate([np.column_stack([zs[p], E[pos[p]]]) for p in tr_ids])
        ytr = np.concatenate([per_p[p]["y"] for p in tr_ids])
        Xte = np.column_stack([zs[pid], E[pos[pid]]])
        base = LogisticRegression(C=1.0).fit(Xtr[:, :1], ytr)
        full = LogisticRegression(C=1.0).fit(Xtr, ytr)
        coefs.append(full.coef_[0])
        out_p[pid] = {"y": per_p[pid]["y"],
                      "twin": base.predict_proba(Xte[:, :1])[:, 1],
                      "twin_eeg": full.predict_proba(Xte)[:, 1]}
    y = np.concatenate([v["y"] for v in out_p.values()])
    res = {m: _metrics(y, np.concatenate([v[m] for v in out_p.values()])) for m in ("twin", "twin_eeg")}
    res["eeg_vs_no_eeg"] = _paired_bootstrap(out_p, "twin_eeg", "twin")
    c = np.array(coefs)
    res["coefficients"] = {name: {"mean": float(c[:, j].mean()), "sd": float(c[:, j].std())}
                           for j, name in enumerate(["twin_z"] + STATE_FEATURES + ["has_eeg"])}
    res["coverage"] = float(E[:, -1].mean())
    if verbose:
        print(f"    [D] EEG coverage {res['coverage']:.0%} of questions")
    return res
