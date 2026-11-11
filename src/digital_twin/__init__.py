"""
src/digital_twin — the data-driven Cognitive Digital Twin (Phase 2).

    data.py        load + time-align EEG trials and per-question answers
    features.py    relative band power, engagement / fatigue indices, connectivity
    ability.py     Bayesian state-space ability model (probit ADF updates)
    markov.py      engagement-state Markov chain with cohort shrinkage
    twin.py        CognitiveTwin: update / recommend / forecast / snapshot
    cohort.py      data-derived task signatures, coupling changes, visit trends
    validation.py  leave-one-participant-out tests A-D
    figures.py     report figures

Entry point: `python build_digital_twin.py`.

intervention_engine.py is the earlier rule-based prototype; it is kept for reference only
and is not used by the twin or the dashboard.
"""
from .ability import Population, AbilityState, fit_population
from .twin import CognitiveTwin

__all__ = ["Population", "AbilityState", "fit_population", "CognitiveTwin"]
