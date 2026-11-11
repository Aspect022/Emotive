"""
src/digital_twin/ability.py
Bayesian state-space model of a participant's abilities (the "behavioural core" of the twin).

Latent state   x = [g, d_arith, d_pattern, d_memory, d_reading, d_attention]
               ability in task k:  a_k = g + d_k
Prior          x ~ N(0, diag(sg^2, sd^2, ..., sd^2))
Observation    P(correct | x) = Phi(a_k - b[k, level])         (probit item response)
Drift          before each question  P <- P + q*I              (state can change in a visit)

Because the observation is probit and the state is Gaussian, each answer can be absorbed
exactly by moment matching (assumed-density filtering, the update used by TrueSkill):

    s^2 = 1 + h'Ph,   z = y (h'm - b) / s,   v = phi(z)/Phi(z),   w = v (v + z)
    m  <- m + y v P h / s
    P  <- P - w (P h)(P h)' / s^2          with h = e_g + e_k,  y in {+1, -1}

Shared g lets evidence from one task inform the others, so the twin can make a prediction
for a task the participant has never attempted.

Thresholds b[k, level] are set so the population marginal matches the observed accuracy:
    b = -sqrt(1 + sg^2 + sd^2) * Phi^{-1}(p_hat[k, level]).
Hyper-parameters (sg, sd, q) are chosen by one-step-ahead log-likelihood on the training
participants only.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri, log_ndtr

from .data import TASKS, LEVELS

K = len(TASKS)
DIM = K + 1
TASK_IDX = {t: i for i, t in enumerate(TASKS)}
TARGET_SUCCESS = 0.85   # "Eighty-five percent rule" for learning (Wilson et al., 2019)


def _phi(z):
    return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)


def _h(task: str) -> np.ndarray:
    h = np.zeros(DIM)
    h[0] = 1.0
    h[1 + TASK_IDX[task]] = 1.0
    return h


# ─────────────────────────────────────────────────────────────────────────────
# Population model
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Population:
    sg: float = 0.6
    sd: float = 0.4
    drift: float = 0.0
    thresholds: dict = field(default_factory=dict)      # (task, level) -> b
    rates: dict = field(default_factory=dict)           # (task, level) -> pooled accuracy
    rt: dict = field(default_factory=dict)               # (task, level) -> (mean, sd) of log RT
    mix: dict = field(default_factory=dict)              # task -> typical difficulty list

    @classmethod
    def fit(cls, q: pd.DataFrame, sg=0.6, sd=0.4, drift=0.0) -> "Population":
        pop = cls(sg=sg, sd=sd, drift=drift)
        scale = np.sqrt(1 + sg ** 2 + sd ** 2)
        for t in TASKS:
            for lv in LEVELS:
                sub = q[(q.task == t) & (q.difficulty == lv)]
                k_ = sub.correct.sum()
                n_ = len(sub)
                # Beta(1,1)-smoothed rate; fall back to neighbouring level if empty
                p = (k_ + 1) / (n_ + 2) if n_ else np.nan
                pop.rates[(t, lv)] = p
                lrt = np.log(sub.rt.clip(lower=0.5)) if n_ else pd.Series(dtype=float)
                pop.rt[(t, lv)] = (float(lrt.mean()) if n_ else np.nan,
                                   float(lrt.std()) if n_ > 1 else 0.5)
            for lv in LEVELS:
                if np.isnan(pop.rates[(t, lv)]):
                    known = [pop.rates[(t, l2)] for l2 in LEVELS if not np.isnan(pop.rates[(t, l2)])]
                    pop.rates[(t, lv)] = float(np.mean(known)) if known else 0.7
                pop.thresholds[(t, lv)] = float(-scale * ndtri(pop.rates[(t, lv)]))
            # typical 10-question difficulty mix for this task
            per_sess = q[q.task == t].groupby("session_id").difficulty.apply(tuple)
            pop.mix[t] = list(per_sess.mode().iloc[0]) if len(per_sess) else ["medium"] * 10
        return pop

    def prior(self) -> "AbilityState":
        P = np.diag([self.sg ** 2] + [self.sd ** 2] * K)
        return AbilityState(self, np.zeros(DIM), P)

    def to_dict(self) -> dict:
        return {
            "sg": self.sg, "sd": self.sd, "drift": self.drift,
            "thresholds": {f"{t}|{lv}": b for (t, lv), b in self.thresholds.items()},
            "rates": {f"{t}|{lv}": r for (t, lv), r in self.rates.items()},
            "mix": self.mix,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Per-participant state
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class AbilityState:
    pop: Population
    m: np.ndarray
    P: np.ndarray
    n_seen: np.ndarray = field(default_factory=lambda: np.zeros(K, dtype=int))

    def copy(self) -> "AbilityState":
        return AbilityState(self.pop, self.m.copy(), self.P.copy(), self.n_seen.copy())

    # predictions -------------------------------------------------------------
    def predict(self, task: str, level: str) -> float:
        h = _h(task)
        s = np.sqrt(1.0 + h @ self.P @ h + self.pop.drift * 2)
        return float(ndtr((h @ self.m - self.pop.thresholds[(task, level)]) / s))

    def ability(self, task: str) -> tuple[float, float]:
        h = _h(task)
        return float(h @ self.m), float(np.sqrt(h @ self.P @ h))

    def expected_accuracy(self, task: str, level: str = "medium") -> float:
        return self.predict(task, level)

    # update ------------------------------------------------------------------
    def step(self):
        if self.pop.drift > 0:
            self.P = self.P + self.pop.drift * np.eye(DIM)

    def update(self, task: str, level: str, correct: int) -> float:
        """Absorb one answer. Returns the predictive P(correct) made *before* the update."""
        self.step()
        h = _h(task)
        Ph = self.P @ h
        s2 = 1.0 + h @ Ph
        s = np.sqrt(s2)
        mu = h @ self.m - self.pop.thresholds[(task, level)]
        p_before = float(ndtr(mu / s))
        y = 1.0 if correct else -1.0
        z = y * mu / s
        v = float(np.exp(np.log(_phi(z)) - log_ndtr(z)))
        w = v * (v + z)
        self.m = self.m + y * v * Ph / s
        self.P = self.P - w * np.outer(Ph, Ph) / s2
        self.P = 0.5 * (self.P + self.P.T)
        self.n_seen[TASK_IDX[task]] += 1
        return p_before

    # decision support --------------------------------------------------------
    def info_gain(self, task: str, level: str = "medium") -> float:
        """Expected drop in total posterior variance of the 5 task abilities from one question."""
        H = np.stack([_h(t) for t in TASKS])
        before = np.trace(H @ self.P @ H.T)
        p = self.predict(task, level)
        after = 0.0
        for y, py in ((1, p), (0, 1 - p)):
            st = self.copy()
            st.pop = Population(**{**self.pop.__dict__, "drift": 0.0})
            st.update(task, level, y)
            after += py * np.trace(H @ st.P @ H.T)
        return float(before - after)

    def suggested_level(self, task: str) -> str:
        """Difficulty whose predicted success is closest to the 85% learning target."""
        return min(LEVELS, key=lambda lv: abs(self.predict(task, lv) - TARGET_SUCCESS))

    def score_distribution(self, task: str, n_draws: int = 2000, rng=None) -> np.ndarray:
        """Predictive distribution of the score (0..10) on a fresh 10-question activity."""
        rng = rng or np.random.default_rng(0)
        mix = self.pop.mix[task]
        h = _h(task)
        a = rng.normal(h @ self.m, np.sqrt(h @ self.P @ h), n_draws)
        b = np.array([self.pop.thresholds[(task, lv)] for lv in mix])
        p = ndtr(a[:, None] - b[None, :])                    # (draws, n_q)
        pmf = np.zeros((n_draws, len(mix) + 1))
        pmf[:, 0] = 1.0
        for j in range(len(mix)):                              # Poisson-binomial DP
            pj = p[:, j:j + 1]
            pmf[:, 1:] = pmf[:, 1:] * (1 - pj) + pmf[:, :-1] * pj
            pmf[:, 0] *= (1 - p[:, j])
        return pmf.mean(0)


# ─────────────────────────────────────────────────────────────────────────────
# Running the filter and fitting hyper-parameters
# ─────────────────────────────────────────────────────────────────────────────
def filter_participant(pop: Population, q: pd.DataFrame, record: bool = False):
    """Run the twin over one participant's questions in visit order.

    Returns (state, predictions) and, if record=True, the posterior after every answer.
    """
    st = pop.prior()
    preds, trace = [], []
    for task, level, y in zip(q.task.values, q.difficulty.values, q.correct.values):
        preds.append(st.update(task, level, y))
        if record:
            trace.append({t: st.ability(t) for t in TASKS})
    return (st, np.array(preds), trace) if record else (st, np.array(preds))


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


GRID = {
    "sg": [0.3, 0.45, 0.6, 0.8],
    "sd": [0.0, 0.1, 0.2, 0.35],
    "drift": [0.0, 0.01, 0.03],
}


def fit_population(q: pd.DataFrame, grid: dict | None = None) -> tuple[Population, dict]:
    """Pick (sg, sd, drift) by one-step-ahead log-loss on these participants."""
    grid = grid or GRID
    best, scores = None, {}
    groups = [g for _, g in q.groupby("participant_id")]
    for sg, sd, dr in itertools.product(grid["sg"], grid["sd"], grid["drift"]):
        pop = Population.fit(q, sg, sd, dr)
        ys, ps = [], []
        for g in groups:
            _, p = filter_participant(pop, g)
            ys.append(g.correct.values); ps.append(p)
        ll = log_loss(np.concatenate(ys), np.concatenate(ps))
        scores[(sg, sd, dr)] = ll
        if best is None or ll < best[0]:
            best = (ll, pop)
    return best[1], scores


# ─────────────────────────────────────────────────────────────────────────────
# Baselines
# ─────────────────────────────────────────────────────────────────────────────
def predict_population(pop: Population, q: pd.DataFrame) -> np.ndarray:
    return np.array([pop.rates[(t, lv)] for t, lv in zip(q.task, q.difficulty)])


def predict_elo(pop: Population, q: pd.DataFrame, k: float) -> np.ndarray:
    """Classic Elo: one scalar rating, logistic link, difficulty from population rates."""
    r, out = 0.0, []
    for t, lv, y in zip(q.task, q.difficulty, q.correct):
        base = np.log(pop.rates[(t, lv)] / (1 - pop.rates[(t, lv)]))
        p = 1 / (1 + np.exp(-(base + r)))
        out.append(p)
        r += k * (y - p)
    return np.array(out)


def fit_elo_k(pop: Population, q: pd.DataFrame, ks=(0.05, 0.1, 0.2, 0.3, 0.5)) -> float:
    groups = [g for _, g in q.groupby("participant_id")]
    def ll(k):
        return log_loss(np.concatenate([g.correct.values for g in groups]),
                        np.concatenate([predict_elo(pop, g, k) for g in groups]))
    return min(ks, key=ll)
