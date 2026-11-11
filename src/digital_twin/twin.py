"""
src/digital_twin/twin.py
CognitiveTwin: one participant's living model, built only from their own data plus the
cohort-level priors.

  behaviour   AbilityState (Bayesian, updated after every answer)
  neural      per-task EEG state features and a fatigue trend over the visit
  dynamics    engagement Markov chain (hierarchically shrunk to the cohort)
  decoder     optional CogProfile-Net outputs (how decodable each task is for this person)

What the twin can do
  update_answer()   absorb a new answer (the twin keeps evolving)
  recommend()       which task to assess next (largest expected information gain),
                    which task is a relative weakness (only when the posterior is sure),
                    and the difficulty level closest to the 85% success target
  forecast()        score distribution for a fresh activity in every task, and the
                    engagement-state forecast for the next two minutes
  snapshot()        JSON-ready summary for the dashboard (anonymised code only)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import markov
from .ability import AbilityState, Population, TASK_IDX, _h
from .data import TASKS, LEVELS, TASK_LABELS
from .features import STATE_FEATURES


@dataclass
class CognitiveTwin:
    code: str
    ability: AbilityState
    history: list = field(default_factory=list)       # one dict per answered question
    neural: dict = field(default_factory=dict)
    engagement: dict = field(default_factory=dict)
    decoder: dict | None = None
    observed: dict = field(default_factory=dict)

    # ── construction ─────────────────────────────────────────────────────────
    @classmethod
    def build(cls, code: str, pop: Population, q: pd.DataFrame, tr: pd.DataFrame,
              T_pop: np.ndarray, kappa: float, cuts: np.ndarray,
              decoder: dict | None = None) -> "CognitiveTwin":
        twin = cls(code=code, ability=pop.prior(), decoder=decoder)
        for r in q.itertuples(index=False):
            twin.update_answer(r.task, r.difficulty, r.correct,
                               t=float(r.visit_time), rt=float(r.rt), timed_out=int(r.timed_out))

        # observed behaviour per task
        for t in TASKS:
            sub = q[q.task == t]
            if len(sub):
                lrt = np.log(sub.rt.clip(lower=0.5))
                ref = np.array([pop.rt[(t, lv)] for lv in sub.difficulty])
                twin.observed[t] = {
                    "n": int(len(sub)),
                    "accuracy": float(sub.correct.mean()),
                    "expected_accuracy": float(np.mean([pop.rates[(t, lv)] for lv in sub.difficulty])),
                    "timeouts": int(sub.timed_out.sum()),
                    "speed_z": float(np.mean((ref[:, 0] - lrt.values) / ref[:, 1])),  # + = faster
                }

        # neural state: per-task means of within-subject z-scored features
        twin.neural = {
            "per_task": {t: {f: float(tr.loc[tr.task == t, f].mean())
                             for f in STATE_FEATURES} for t in TASKS if (tr.task == t).any()},
            "n_trials": int(len(tr)),
        }
        minutes = tr.visit_time.values / 60.0
        for f in ("fatigue", "engagement"):
            twin.neural[f"{f}_trend"] = _slope(minutes, tr[f + "_raw"].values)

        # engagement dynamics
        states = markov.discretise(tr.engagement_raw.values, cuts)
        pairs = markov.transitions(states, tr.visit_time.values)
        T = markov.normalise(markov.count_matrix(pairs), T_pop, kappa)
        twin.engagement = {
            "times": np.round(tr.visit_time.values, 1).tolist(),
            "states": states.tolist(),
            "T": T, "n_transitions": int(len(pairs)),
            "occupancy": np.bincount(states, minlength=markov.S) / max(len(states), 1),
        }
        return twin

    # ── evolving ─────────────────────────────────────────────────────────────
    def update_answer(self, task, level, correct, t=None, rt=None, timed_out=0):
        p = self.ability.update(task, level, correct)
        self.history.append({
            "t": None if t is None else round(t, 1), "task": task, "level": level,
            "correct": int(correct), "p_pred": round(p, 4), "rt": rt, "timed_out": timed_out,
            "ability": {k: [round(v, 4) for v in self.ability.ability(k)] for k in TASKS},
        })
        return p

    # ── decision support ─────────────────────────────────────────────────────
    def relative_strengths(self) -> dict:
        """P(ability in task k > participant's mean over the other tasks)."""
        st = self.ability
        out = {}
        for t in TASKS:
            c = _h(t) - np.mean([_h(o) for o in TASKS if o != t], axis=0)
            mu, sd = c @ st.m, np.sqrt(max(c @ st.P @ c, 1e-12))
            out[t] = float(ndtr(mu / sd))
        return out

    def recommend(self) -> dict:
        st = self.ability
        gains = {t: st.info_gain(t) for t in TASKS}
        rel = self.relative_strengths()
        weakest = min(rel, key=rel.get)
        return {
            "next_assessment": max(gains, key=gains.get),
            "info_gain": gains,
            "focus": weakest if rel[weakest] < 0.2 else None,
            "focus_confidence": 1 - rel[weakest],
            "strengths": [t for t, v in rel.items() if v > 0.8],
            "suggested_level": {t: st.suggested_level(t) for t in TASKS},
        }

    def forecast(self, steps: int = 30) -> dict:
        T = self.engagement["T"]
        last = np.zeros(markov.S)
        last[self.engagement["states"][-1]] = 1.0
        return {
            "score_pmf": {t: self.ability.score_distribution(t).tolist() for t in TASKS},
            "engagement_next": markov.forecast(T, last, steps).tolist(),
        }

    # ── export ───────────────────────────────────────────────────────────────
    def snapshot(self) -> dict:
        st = self.ability
        ab = {}
        for t in TASKS:
            mu, sd = st.ability(t)
            ab[t] = {
                "mean": mu, "sd": sd,
                "acc_medium": st.expected_accuracy(t, "medium"),
                "acc_medium_lo": float(ndtr(mu - 1.645 * sd - st.pop.thresholds[(t, "medium")])),
                "acc_medium_hi": float(ndtr(mu + 1.645 * sd - st.pop.thresholds[(t, "medium")])),
                "n_seen": int(st.n_seen[TASK_IDX[t]]),
            }
        eng = self.engagement
        T = eng["T"]
        return {
            "code": self.code,
            "ability": ab,
            "state": {"m": st.m.tolist(), "P": st.P.tolist()},
            "observed": self.observed,
            "relative_strength": self.relative_strengths(),
            "recommend": self.recommend(),
            "forecast": self.forecast(),
            "history": self.history,
            "neural": self.neural,
            "engagement": {
                "times": eng["times"], "states": eng["states"],
                "T": T.tolist(), "stationary": markov.stationary(T).tolist(),
                "dwell_s": markov.dwell_seconds(T).tolist(),
                "occupancy": eng["occupancy"].tolist(), "n_transitions": eng["n_transitions"],
            },
            "decoder": self.decoder,
        }


def _slope(x: np.ndarray, y: np.ndarray) -> dict:
    """OLS slope with standard error."""
    if len(x) < 3 or np.ptp(x) == 0:
        return {"slope": 0.0, "se": float("nan"), "n": int(len(x))}
    X = np.column_stack([np.ones_like(x), x])
    beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (len(x) - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    return {"slope": float(beta[1]), "se": float(np.sqrt(cov[1, 1])), "n": int(len(x)),
            "start": float(beta[0])}
