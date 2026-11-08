"""
src/xai/cortical_mapping.py
Cortical Topography and Neuro-Anatomical Mapping for the 14-channel Emotiv EPOC X Montage.

Maps 10-20 electrode positions to:
  1. Anatomical Cortical Lobes
  2. Brodmann Areas (BAs)
  3. Canonical Functional Brain Networks (CEN, DMN, SN, DAN, VN)
  4. Task-specific neurological expectations for the 5 cognitive tasks
"""

from typing import Dict, List, Tuple, Any

# ── 14-Channel Emotiv EPOC X Montage Mapping ──────────────────────────────────
# Standard 2D polar projection coordinates: center Cz = (0, 0), nose points to +Y.
# Coordinates are normalized to unit radius circle [-1.0, 1.0].
ELECTRODE_MONTAGE: Dict[str, Dict[str, Any]] = {
    "AF3": {
        "name": "Antero-Frontal 3 (Left)",
        "lobe": "Prefrontal",
        "hemisphere": "Left",
        "brodmann": "BA 9/10 (Frontopolar / Anterior Prefrontal Cortex)",
        "coord_2d": (-0.38, 0.72),
        "primary_function": "Executive control, working memory gating, attentional orientation, ocular artifact monitoring.",
        "associated_networks": ["Salience Network (SN)", "Central Executive Network (CEN)"],
    },
    "AF4": {
        "name": "Antero-Frontal 4 (Right)",
        "lobe": "Prefrontal",
        "hemisphere": "Right",
        "brodmann": "BA 9/10 (Frontopolar / Anterior Prefrontal Cortex)",
        "coord_2d": (0.38, 0.72),
        "primary_function": "Inhibitory control, vigilance maintenance, cognitive branching.",
        "associated_networks": ["Salience Network (SN)", "Ventral Attention Network (VAN)"],
    },
    "F7": {
        "name": "Frontal 7 (Left Inferior)",
        "lobe": "Frontal",
        "hemisphere": "Left",
        "brodmann": "BA 45/47 (Inferior Frontal Gyrus / Broca's Area Proximity)",
        "coord_2d": (-0.72, 0.45),
        "primary_function": "Verbal processing, inner speech, semantic retrieval, working memory phonological loop.",
        "associated_networks": ["Language Network", "Central Executive Network (CEN)"],
    },
    "F3": {
        "name": "Frontal 3 (Left Dorsolateral)",
        "lobe": "Frontal",
        "hemisphere": "Left",
        "brodmann": "BA 9/46 (Dorsolateral Prefrontal Cortex - DLPFC)",
        "coord_2d": (-0.38, 0.45),
        "primary_function": "Working memory manipulation, mental arithmetic calculation, rule-guided cognitive flexibility.",
        "associated_networks": ["Central Executive Network (CEN)", "Frontoparietal Control Network (FPN)"],
    },
    "F4": {
        "name": "Frontal 4 (Right Dorsolateral)",
        "lobe": "Frontal",
        "hemisphere": "Right",
        "brodmann": "BA 9/46 (Dorsolateral Prefrontal Cortex - DLPFC)",
        "coord_2d": (0.38, 0.45),
        "primary_function": "Sustained attention, spatial working memory, error monitoring, non-verbal abstract reasoning.",
        "associated_networks": ["Central Executive Network (CEN)", "Dorsal Attention Network (DAN)"],
    },
    "F8": {
        "name": "Frontal 8 (Right Inferior)",
        "lobe": "Frontal",
        "hemisphere": "Right",
        "brodmann": "BA 45/47 (Right Inferior Frontal Gyrus)",
        "coord_2d": (0.72, 0.45),
        "primary_function": "Response inhibition, selective attentional gating, emotional valence processing.",
        "associated_networks": ["Ventral Attention Network (VAN)", "Salience Network (SN)"],
    },
    "FC5": {
        "name": "Fronto-Central 5 (Left)",
        "lobe": "Fronto-Central",
        "hemisphere": "Left",
        "brodmann": "BA 6 (Premotor Cortex and Supplementary Motor Area)",
        "coord_2d": (-0.65, 0.22),
        "primary_function": "Motor planning, cognitive-motor interface, sensorimotor rhythm modulation (Mu wave).",
        "associated_networks": ["Sensorimotor Network (SMN)"],
    },
    "FC6": {
        "name": "Fronto-Central 6 (Right)",
        "lobe": "Fronto-Central",
        "hemisphere": "Right",
        "brodmann": "BA 6 (Premotor Cortex and Supplementary Motor Area)",
        "coord_2d": (0.65, 0.22),
        "primary_function": "Spatial motor coordination, action monitoring, contralateral motor preparation.",
        "associated_networks": ["Sensorimotor Network (SMN)"],
    },
    "T7": {
        "name": "Temporal 7 (Left Mid-Temporal)",
        "lobe": "Temporal",
        "hemisphere": "Left",
        "brodmann": "BA 21/22 (Middle Temporal Gyrus / Wernicke's Area Adjacent)",
        "coord_2d": (-0.85, 0.00),
        "primary_function": "Auditory verbal memory, language comprehension, syntactic integration, semantic representations.",
        "associated_networks": ["Language Network", "Default Mode Network (DMN)"],
    },
    "T8": {
        "name": "Temporal 8 (Right Mid-Temporal)",
        "lobe": "Temporal",
        "hemisphere": "Right",
        "brodmann": "BA 21/22 (Right Middle Temporal Gyrus)",
        "coord_2d": (0.85, 0.00),
        "primary_function": "Environmental sound processing, pitch perception, emotional speech prosody decoding.",
        "associated_networks": ["Auditory Network", "Social/Emotional Network"],
    },
    "P7": {
        "name": "Parietal 7 (Left Inferior Parietal)",
        "lobe": "Parietal",
        "hemisphere": "Left",
        "brodmann": "BA 39/40 (Temporo-Parietal Junction / Angular Gyrus)",
        "coord_2d": (-0.72, -0.45),
        "primary_function": "Numerical quantity processing, mathematical symbol comprehension, cross-modal sensory binding.",
        "associated_networks": ["Frontoparietal Control Network (FPN)", "Dorsal Attention Network (DAN)"],
    },
    "P8": {
        "name": "Parietal 8 (Right Inferior Parietal)",
        "lobe": "Parietal",
        "hemisphere": "Right",
        "brodmann": "BA 39/40 (Right Temporo-Parietal Junction / Supramarginal Gyrus)",
        "coord_2d": (0.72, -0.45),
        "primary_function": "Visuospatial transformation, 3D mental rotation, spatial coordinates representation.",
        "associated_networks": ["Dorsal Attention Network (DAN)", "Visual Spatial Network"],
    },
    "O1": {
        "name": "Occipital 1 (Left Striate)",
        "lobe": "Occipital",
        "hemisphere": "Left",
        "brodmann": "BA 17/18 (Primary Visual Cortex - V1/V2)",
        "coord_2d": (-0.32, -0.80),
        "primary_function": "Visual pattern recognition, orientation and contrast perception, visual Alpha rhythm generator.",
        "associated_networks": ["Visual Network (VN)"],
    },
    "O2": {
        "name": "Occipital 2 (Right Striate)",
        "lobe": "Occipital",
        "hemisphere": "Right",
        "brodmann": "BA 17/18 (Primary Visual Cortex - V1/V2)",
        "coord_2d": (0.32, -0.80),
        "primary_function": "Global visual scene processing, geometric shape extraction, spatial frequency discrimination.",
        "associated_networks": ["Visual Network (VN)"],
    },
}

# ── Cortical Lobe Channel Groupings ───────────────────────────────────────────
CORTICAL_LOBES: Dict[str, List[str]] = {
    "Prefrontal": ["AF3", "AF4"],
    "Frontal": ["F7", "F3", "F4", "F8"],
    "Fronto-Central": ["FC5", "FC6"],
    "Temporal": ["T7", "T8"],
    "Parietal": ["P7", "P8"],
    "Occipital": ["O1", "O2"],
}

# ── Canonical Task-to-Cortical Mappings (5 Cognitive Tasks) ────────────────────
TASK_CORTICAL_MAPPINGS: Dict[int, Dict[str, Any]] = {
    0: {
        "task_name": "Mental Arithmetic",
        "target_channels": ["F3", "P7", "AF3", "F4"],
        "target_lobes": ["Frontal", "Parietal"],
        "canonical_bands": ["Theta", "Beta"],
        "eeg_phenotype": (
            "Elevated Frontal Theta (4-8 Hz) power reflecting working memory load, "
            "coupled with Left Parietal (P7) Beta (13-30 Hz) synchronization during active calculation."
        ),
        "cortical_network": "Frontoparietal Central Executive Network (CEN)",
        "cognitive_load_type": "High Working Memory Manipulation & Mathematical Retrieval",
    },
    1: {
        "task_name": "Pattern Recognition",
        "target_channels": ["O1", "O2", "P8", "P7"],
        "target_lobes": ["Occipital", "Parietal"],
        "canonical_bands": ["Alpha", "Gamma"],
        "eeg_phenotype": (
            "Occipital (O1, O2) Alpha (8-13 Hz) desynchronization (suppression) reflecting active visual processing, "
            "alongside Parietal Gamma (30-45 Hz) phase synchrony for geometric feature binding."
        ),
        "cortical_network": "Dorsal Visual Stream & Spatial Feature Network",
        "cognitive_load_type": "Visual Feature Extraction & Gestalt Reasoning",
    },
    2: {
        "task_name": "Working Memory",
        "target_channels": ["F3", "F4", "AF3", "P7", "P8"],
        "target_lobes": ["Prefrontal", "Frontal", "Parietal"],
        "canonical_bands": ["Theta", "Alpha"],
        "eeg_phenotype": (
            "Fronto-midline Theta enhancement proportional to item load (n-back / digit span), "
            "with Parietal Alpha gating protecting active memory buffers against sensory distractors."
        ),
        "cortical_network": "Fronto-Parietal Working Memory Buffer Network",
        "cognitive_load_type": "Active Retention, Sequencing & Retrieval Under Load",
    },
    3: {
        "task_name": "Reading Comprehension",
        "target_channels": ["T7", "F7", "P7", "AF3"],
        "target_lobes": ["Temporal", "Frontal"],
        "canonical_bands": ["Beta", "Theta"],
        "eeg_phenotype": (
            "Left Temporal (T7) and Left Inferior Frontal (F7) Beta coherence representing lexical access "
            "and syntactic integration, with low Occipital Alpha during reading passage scanning."
        ),
        "cortical_network": "Left-Hemispheric Language & Semantic Access Network",
        "cognitive_load_type": "Linguistic Decoding & Syntactic-Semantic Integration",
    },
    4: {
        "task_name": "Sustained Attention",
        "target_channels": ["AF3", "AF4", "F4", "FC6"],
        "target_lobes": ["Prefrontal", "Frontal"],
        "canonical_bands": ["Beta", "Theta", "Engagement_Ratio"],
        "eeg_phenotype": (
            "Stable Prefrontal Engagement Ratio (Beta / (Alpha + Theta)) across AF3/AF4/F4. "
            "Sudden Theta surges signal micro-sleeps or attentional lapse events."
        ),
        "cortical_network": "Salience & Frontoparietal Vigilance Network",
        "cognitive_load_type": "Continuous Sensory Monitoring & Distractor Suppression",
    },
}


def get_brain_region_summary() -> Dict[str, Dict[str, Any]]:
    """Returns a lookup dictionary mapping electrode names to region and functions."""
    return ELECTRODE_MONTAGE


def get_task_activation_expectation(task_id_or_name: Any) -> Dict[str, Any]:
    """
    Returns the neuro-anatomical expectation for a given task ID (0-4) or name.
    """
    if isinstance(task_id_or_name, int):
        return TASK_CORTICAL_MAPPINGS.get(task_id_or_name, TASK_CORTICAL_MAPPINGS[0])

    name_lower = str(task_id_or_name).lower()
    for task_info in TASK_CORTICAL_MAPPINGS.values():
        if name_lower in task_info["task_name"].lower():
            return task_info
    return TASK_CORTICAL_MAPPINGS[0]


def get_electrode_coordinates() -> Dict[str, Tuple[float, float]]:
    """Returns a dictionary of electrode names to (x, y) 2D normalized coordinates."""
    return {ch: info["coord_2d"] for ch, info in ELECTRODE_MONTAGE.items()}
