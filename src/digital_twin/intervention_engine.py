"""
src/digital_twin/intervention_engine.py
Personalized Cognitive Digital Twin & Neuro-Adaptive Prescription Engine.

Maps real-time EEG Dirichlet probabilities, frontal engagement ratio, and fatigue markers
to targeted, evidence-based cognitive training regimens and projected future trajectories.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

TASK_NAMES = ["Mental Arithmetic", "Pattern Recognition", "Working Memory", "Reading Comprehension", "Sustained Attention"]


@dataclass
class CognitiveState:
    """
    Captures an individual's multi-dimensional cognitive snapshot.
    """
    probabilities: Dict[str, float]
    uncertainty: float                       # Dirichlet epistemic vacuity u = K/S in [0, 1]
    engagement_index: float                  # Beta / (Alpha + Theta)
    fatigue_index: float                     # Theta / Alpha ratio
    dominant_task: str
    deficits: List[str] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)


@dataclass
class CognitiveIntervention:
    """
    Prescription for cognitive enhancement targeting specific cortical networks.
    """
    target_domain: str
    activity_name: str
    difficulty_level: str                    # Beginner, Intermediate, Advanced
    schedule: str                            # e.g., "15 min/day, 4 days/week"
    neuro_target: str                        # Anatomical & network target
    eeg_biomarker_objective: str             # Specific oscillatory target
    exercises: List[str]                     # Practical training drills
    lifestyle_pacing: str                    # Biofeedback, breathing, rest protocol


# ── Canonical Neuro-Adaptive Training Protocol Catalog ────────────────────────
INTERVENTION_CATALOG: Dict[str, Dict[str, Any]] = {
    "Working Memory": {
        "activity_name": "Adaptive Dual N-Back & Sequence Span Training",
        "neuro_target": "Bilateral Dorsolateral Prefrontal Cortex (DLPFC: F3/F4) & Fronto-Parietal Working Memory Buffer",
        "eeg_biomarker_objective": "Upregulate Frontal Theta (4-8 Hz) power during item retention; stabilize Parietal Alpha desynchronization.",
        "exercises": [
            "Dual 2-Back audio-spatial task (match auditory letter and spatial grid square)",
            "Reverse Digit Span chunking (5 to 8 digits in reverse order)",
            "Running Memory Span (track last 4 items in an unpredictable visual sequence)",
        ],
        "lifestyle_pacing": "Conduct in the morning before high cognitive load. Pair with 2-minute closed-eye Alpha recovery breaks.",
    },
    "Sustained Attention": {
        "activity_name": "Inhibitory Vigilance & Continuous Performance (Stroop & Flanker)",
        "neuro_target": "Prefrontal Frontopolar Cortex (AF3/AF4) & Anterior Cingulate / Salience Network",
        "eeg_biomarker_objective": "Raise Fronto-Parietal Engagement Ratio (Beta / (Alpha + Theta)); suppress sudden Theta drift lapses.",
        "exercises": [
            "Stroop Color-Word interference training (rapid distractor suppression)",
            "Eriksen Flanker visual target discrimination (respond to central arrow flankers)",
            "Psychomotor Vigilance Task (PVT): maintain response latency under 250ms for 10 minutes",
        ],
        "lifestyle_pacing": "Integrate Box Breathing (4s Inhale, 4s Hold, 4s Exhale, 4s Hold) whenever engagement ratio drops below 0.35.",
    },
    "Pattern Recognition": {
        "activity_name": "Visuospatial Feature Extraction & Gestalt Matrix Reasoning",
        "neuro_target": "Occipito-Parietal Visual Stream (O1/O2, P8) & Ventral Spatial Feature Network",
        "eeg_biomarker_objective": "Amplify Parietal Gamma (30-45 Hz) phase synchrony; enhance visual Alpha desynchronization during stimulus scan.",
        "exercises": [
            "Raven's Progressive Matrices 3x3 geometric completion drills",
            "Speed Visual Search: locate conjunction targets among high-density distractors",
            "Spatial Rotation 3D comparison (Shepard-Metzler isometric figures)",
        ],
        "lifestyle_pacing": "Ensure high-contrast screen calibration and reduce ambient glare to preserve visual contrast sensitivity.",
    },
    "Reading Comprehension": {
        "activity_name": "Lexical Parsing, Semantic Integration & Active Retrieval Drills",
        "neuro_target": "Left Temporal-Parietal Network (T7, P7, F7: Wernicke-Broca axis)",
        "eeg_biomarker_objective": "Elevate Left Temporal Beta (13-30 Hz) power; decrease excess low-frequency drifting during paragraph parsing.",
        "exercises": [
            "Rapid Serial Visual Presentation (RSVP) text reading at 350-450 WPM with instant recall testing",
            "Syntactic Ambiguity resolution exercises (complex garden-path sentence parsing)",
            "Two-Sentence Active Retrieval: read a technical paragraph, immediately summarize in 15 words without looking",
        ],
        "lifestyle_pacing": "Hydration break and 20-20-20 visual rest (every 20 mins, look 20 feet away for 20 seconds).",
    },
    "Mental Arithmetic": {
        "activity_name": "Quantitative Fact Retrieval & Multi-Step Working Memory Calculation",
        "neuro_target": "Left Intraparietal Sulcus / Angular Gyrus (P7) & Left DLPFC (F3)",
        "eeg_biomarker_objective": "Strengthen Left Parietal Beta phase synchronization; optimize Frontal-Parietal Theta-Beta coherence.",
        "exercises": [
            "Mental Speed Calculation: 2-digit multiplication and division under strict 5-second countdowns",
            "Chisenbop / Abacus mental visual imagery manipulation",
            "Target-Sum Arithmetic Puzzles: identify combinations yielding target integers under time pressure",
        ],
        "lifestyle_pacing": "Perform mental math training early in work sessions before ego depletion and mental fatigue accumulate.",
    },
}


def analyze_cognitive_telemetry(
    prob_vector: np.ndarray,
    uncertainty: float,
    engagement_index: float,
    fatigue_index: float,
) -> CognitiveState:
    """
    Transforms raw model output vectors and telemetry into an interpreted CognitiveState.

    Args:
        prob_vector: (5,) array of probabilities for [Arithmetic, Pattern, Memory, Comprehension, Attention]
        uncertainty: Epistemic uncertainty u in [0, 1]
        engagement_index: Fronto-parietal engagement ratio
        fatigue_index: Theta / Alpha ratio
    """
    prob_dict = {name: float(prob_vector[i]) for i, name in enumerate(TASK_NAMES)}
    dominant_task = TASK_NAMES[int(np.argmax(prob_vector))]

    # Identify strengths (top 40% performance or highest probability)
    # Identify deficits (scores significantly below baseline or lowest probability)
    sorted_tasks = sorted(prob_dict.items(), key=lambda x: x[1])
    deficits = [task for task, p in sorted_tasks[:2] if p < 0.22]
    if not deficits:
        deficits = [sorted_tasks[0][0]]  # lowest area is the primary intervention target

    strengths = [task for task, p in sorted_tasks if p >= 0.22]
    if not strengths:
        strengths = [sorted_tasks[-1][0]]

    return CognitiveState(
        probabilities=prob_dict,
        uncertainty=float(uncertainty),
        engagement_index=float(engagement_index),
        fatigue_index=float(fatigue_index),
        dominant_task=dominant_task,
        deficits=deficits,
        strengths=strengths,
    )


def recommend_interventions(state: CognitiveState) -> List[CognitiveIntervention]:
    """
    Produces a prioritized list of cognitive interventions tailored to identified deficits.
    """
    recommendations = []

    for deficit in state.deficits:
        catalog_info = INTERVENTION_CATALOG.get(deficit, INTERVENTION_CATALOG["Working Memory"])

        # Determine difficulty based on engagement index and uncertainty
        if state.uncertainty > 0.40 or state.fatigue_index > 1.2:
            difficulty = "Beginner (Calibrated Baseline)"
            schedule = "10 mins/day, 3 days/week (Gentle pacing)"
        elif state.engagement_index > 0.60:
            difficulty = "Advanced (Intensive Neuro-Plasticity)"
            schedule = "25 mins/day, 5 days/week"
        else:
            difficulty = "Intermediate (Structured Progressive)"
            schedule = "15 mins/day, 4 days/week"

        intervention = CognitiveIntervention(
            target_domain=deficit,
            activity_name=catalog_info["activity_name"],
            difficulty_level=difficulty,
            schedule=schedule,
            neuro_target=catalog_info["neuro_target"],
            eeg_biomarker_objective=catalog_info["eeg_biomarker_objective"],
            exercises=catalog_info["exercises"],
            lifestyle_pacing=catalog_info["lifestyle_pacing"],
        )
        recommendations.append(intervention)

    return recommendations


def simulate_adaptive_trajectory(
    current_state: CognitiveState,
    target_deficit: str,
    n_sessions: int = 30,
    learning_rate: float = 0.08,
) -> Dict[str, Any]:
    """
    Simulates projected cognitive profile trajectory over future training sessions.

    Models:
      1. Asymptotic capability improvement on the target deficit:
         P_target(t) = P_0 + (P_max - P_0) * (1 - exp(-k * t))
      2. Uncertainty reduction:
         u(t) = u_0 * exp(-k_u * t)
      3. Engagement index stabilization.
    """
    p_initial = current_state.probabilities[target_deficit]
    p_max = 0.45  # Target balanced mastery

    sessions = list(range(1, n_sessions + 1))
    p_target_curve = []
    uncertainty_curve = []
    engagement_curve = []

    for t in sessions:
        # Non-linear learning curve with diminishing returns
        p_t = p_initial + (p_max - p_initial) * (1.0 - np.exp(-learning_rate * t))
        p_t += float(np.random.normal(0, 0.008))  # Day-to-day neuro-variability
        p_target_curve.append(round(float(p_t), 4))

        u_t = max(0.08, current_state.uncertainty * np.exp(-0.06 * t) + float(np.random.normal(0, 0.005)))
        uncertainty_curve.append(round(float(u_t), 4))

        ei_t = min(0.85, current_state.engagement_index + 0.012 * t + float(np.random.normal(0, 0.01)))
        engagement_curve.append(round(float(ei_t), 4))

    return {
        "target_deficit": target_deficit,
        "n_sessions": n_sessions,
        "sessions": sessions,
        "capability_trajectory": p_target_curve,
        "uncertainty_trajectory": uncertainty_curve,
        "engagement_trajectory": engagement_curve,
        "predicted_improvement_pct": round(float((p_target_curve[-1] - p_initial) * 100), 2),
    }
