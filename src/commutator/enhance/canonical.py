"""Orientation handling and protocol-aligned slicing.

The enhancer is a 2.5D network: it sees stacks of slices whose in-plane axes are
(PE1, readout), i.e. the plane in which phase-resolution loss happens. Volumes are
first reoriented to RAS (nibabel conventions, lossless axis permutation/flip), then
transposed so that axis 0 = PE2 (slice index), axis 1 = PE1, axis 2 = readout.
Default (sagittal MP-RAGE): PE2 = L-R, PE1 = A-P, readout = S-I, so the slices are
sagittal. Every step is an exact permutation/flip and is inverted exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform

_RAS_AXIS = {"R": 0, "L": 0, "A": 1, "P": 1, "S": 2, "I": 2}


@dataclass(frozen=True)
class SliceView:
    to_ras: np.ndarray        # nibabel orientation transform: original -> RAS
    from_ras: np.ndarray      # RAS -> original
    perm: tuple[int, int, int]  # RAS axes -> (pe2, pe1, readout)

    @classmethod
    def create(cls, affine, readout: str = "S", pe1: str = "A", pe2: str = "R") -> "SliceView":
        o = io_orientation(np.asarray(affine))
        ras = axcodes2ornt("RAS")
        axes = [_RAS_AXIS[d.upper()] for d in (pe2, pe1, readout)]
        if sorted(axes) != [0, 1, 2]:
            raise ValueError(f"readout/pe1/pe2 must be three different anatomical axes, got {readout, pe1, pe2}")
        return cls(to_ras=ornt_transform(o, ras), from_ras=ornt_transform(ras, o), perm=tuple(axes))

    def forward(self, vol: np.ndarray) -> np.ndarray:
        """original array -> (pe2, pe1, readout) stack of slices."""
        return np.ascontiguousarray(apply_orientation(vol, self.to_ras).transpose(self.perm))

    def inverse(self, stack: np.ndarray) -> np.ndarray:
        """(pe2, pe1, readout) -> original array layout."""
        ras = stack.transpose(np.argsort(self.perm))
        return np.ascontiguousarray(apply_orientation(ras, self.from_ras))
