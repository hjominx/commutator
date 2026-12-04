"""Acquisition degradation: physics-consistent k-space model (see kspace.py)."""

from .kspace import (Axes, Protocol, acquisition_window, axes_from_anatomy, calibrate_sigma_k, degrade,
                     gfactor_map, pocs_partial_fourier, relative_scan_time, sampled_fraction,
                     sampling_mask, synthetic_phase)
from .protocols import JUNG2024
from .seeds import rngs, seed_for

__all__ = ["Axes", "Protocol", "acquisition_window", "axes_from_anatomy", "calibrate_sigma_k", "degrade",
           "gfactor_map", "pocs_partial_fourier", "relative_scan_time", "sampled_fraction", "sampling_mask",
           "synthetic_phase", "JUNG2024", "rngs", "seed_for"]
