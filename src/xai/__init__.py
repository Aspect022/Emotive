"""
src/xai/__init__.py
Cortical Topography Mapping and Deep Explainable AI for CogProfile-Net.
"""
from .cortical_mapping import (
    ELECTRODE_MONTAGE,
    CORTICAL_LOBES,
    TASK_CORTICAL_MAPPINGS,
    get_brain_region_summary,
    get_task_activation_expectation,
    get_electrode_coordinates,
)

__all__ = [
    "ELECTRODE_MONTAGE",
    "CORTICAL_LOBES",
    "TASK_CORTICAL_MAPPINGS",
    "get_brain_region_summary",
    "get_task_activation_expectation",
    "get_electrode_coordinates",
]
