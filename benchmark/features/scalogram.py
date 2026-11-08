"""
benchmark/features/scalogram.py
Scalograms are ALREADY computed and stored in data/processed/scalograms/scalograms.npy.
This module is now just a thin pass-through — the loader handles memory-mapping.

FREQS_ASC is exported here for use by dataset.py (band binning).
"""
from benchmark.config import FREQS_ASC

# Re-export so other modules can do: from benchmark.features.scalogram import FREQS_ASC
__all__ = ["FREQS_ASC"]
