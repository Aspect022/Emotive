"""Unit tests for the twin's maths (no data needed).  Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.digital_twin.ability import Population, AbilityState, DIM, _h   # noqa: E402
from src.digital_twin import markov                                     # noqa: E402
from src.digital_twin.data import _question_spans                       # noqa: E402


def _pop(sg=0.6, sd=0.4):
    pop = Population(sg=sg, sd=sd)
    for t in ["arithmetic", "pattern", "memory", "comprehension", "attention"]:
        for lv, b in zip(["easy", "medium", "hard"], [-1.0, 0.0, 1.0]):
            pop.thresholds[(t, lv)] = b
            pop.rates[(t, lv)] = 0.7
        pop.mix[t] = ["easy"] * 4 + ["medium"] * 3 + ["hard"] * 3
    return pop


@pytest.mark.parametrize("y", [0, 1])
def test_adf_update_matches_exact_posterior_moments(y):
    """Moment-matched update must equal the true posterior mean/variance of a = h'x."""
    pop = _pop()
    st = pop.prior()
    h = _h("memory")
    m0, v0 = h @ st.m, h @ st.P @ h
    b = pop.thresholds[("memory", "medium")]
    st.update("memory", "medium", y)
    a = np.linspace(-8, 8, 20001)
    prior = np.exp(-0.5 * (a - m0) ** 2 / v0)
    lik = ndtr(a - b) if y else 1 - ndtr(a - b)
    post = prior * lik
    post /= post.sum()
    mean = (a * post).sum()
    var = ((a - mean) ** 2 * post).sum()
    assert np.isclose(h @ st.m, mean, atol=1e-4)
    assert np.isclose(h @ st.P @ h, var, atol=1e-4)


def test_correct_answer_raises_ability_and_shrinks_uncertainty():
    st = _pop().prior()
    mu0, sd0 = st.ability("pattern")
    st.update("pattern", "hard", 1)
    mu1, sd1 = st.ability("pattern")
    assert mu1 > mu0 and sd1 < sd0
    # shared g transfers evidence to an unseen task
    assert st.ability("memory")[0] > 0


def test_prediction_is_calibrated_under_the_prior():
    """Predictive P(correct) for a new participant = population marginal."""
    pop = _pop(sg=0.5, sd=0.3)
    st = pop.prior()
    b = pop.thresholds[("arithmetic", "hard")]
    expected = ndtr(-b / np.sqrt(1 + 0.5 ** 2 + 0.3 ** 2))
    assert np.isclose(st.predict("arithmetic", "hard"), expected)


def test_population_thresholds_reproduce_observed_rates():
    rng = np.random.default_rng(0)
    rows = [{"task": t, "difficulty": lv, "correct": int(rng.random() < p), "rt": 5.0,
             "session_id": f"{t}{i // 10}"}
            for t in ["arithmetic", "pattern", "memory", "comprehension", "attention"]
            for lv, p in zip(["easy", "medium", "hard"], [0.9, 0.7, 0.5]) for i in range(200)]
    q = pd.DataFrame(rows)
    pop = Population.fit(q, sg=0.5, sd=0.2)
    st = pop.prior()
    for t in ["arithmetic", "memory"]:
        for lv in ["easy", "medium", "hard"]:
            assert np.isclose(st.predict(t, lv), pop.rates[(t, lv)], atol=1e-9)


def test_score_distribution_is_a_pmf_with_sane_mean():
    st = _pop().prior()
    pmf = st.score_distribution("attention")
    assert pmf.shape == (11,) and np.isclose(pmf.sum(), 1)
    expected = sum(st.predict("attention", lv) for lv in st.pop.mix["attention"])
    assert abs((pmf * np.arange(11)).sum() - expected) < 0.15


def test_markov_shrinkage_and_stationary():
    T_pop = np.array([[.6, .3, .1], [.3, .4, .3], [.1, .3, .6]])
    C = np.array([[10, 0, 0], [0, 0, 0], [0, 0, 0]])
    T = markov.normalise(C, T_pop, kappa=10)
    assert np.allclose(T[1], T_pop[1])            # no data -> cohort row
    assert T[0, 0] > T_pop[0, 0]                  # data pulls toward own dynamics
    pi = markov.stationary(T_pop)
    assert np.allclose(pi @ T_pop, pi) and np.isclose(pi.sum(), 1)


def test_transitions_skip_gaps():
    states = np.array([0, 1, 2, 2])
    times = np.array([0., 4., 30., 34.])          # 26 s break between 2nd and 3rd
    pairs = markov.transitions(states, times)
    assert pairs.tolist() == [[0, 1], [2, 2]]


def test_question_spans_cover_duration():
    ans = [{"timeTaken": 3}] * 10
    for task in ["arithmetic", "memory", "comprehension"]:
        spans = _question_spans(task, ans, 90.0)
        assert np.isclose(spans[-1][2], 90.0)
        assert all(s0 <= s1 < s2 for s0, s1, s2 in spans)
