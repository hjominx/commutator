"""Protocols that mirror a published volumetry validation of DL-enhanced accelerated 3D T1.

Jung et al., Neuroradiology 2024 (3T Siemens Skyra, 32-ch head coil, sagittal 3D MP-RAGE, 1 mm):

* conventional: phase resolution 100 %, GRAPPA 2
* simulated acceleration: phase resolution 0.6 / 0.5 / 0.4 (levels 1-3), retrospective
  k-space undersampling of the conventional scan
* prospective accelerated scan: phase resolution 60 % with GRAPPA 3, ~100 s

With PE lines / R as the time model:  L1 0.60, L2 0.50, L3 0.40, VAL 0.60 x 2/3 = 0.40.
So L3 and VAL take the same time but lose different information: L3 loses high
spatial frequencies (blur, resolution), VAL loses less resolution and pays in noise
(g-factor). That makes "same scan time" a poor equivalence class for volumetry,
and it is a design factor here.
"""

from __future__ import annotations

from .kspace import Protocol

CONV = Protocol("conv", phase_resolution=1.0, pi_factor=2.0)
L1 = Protocol("L1_pr60", phase_resolution=0.6, pi_factor=2.0)
L2 = Protocol("L2_pr50", phase_resolution=0.5, pi_factor=2.0)
L3 = Protocol("L3_pr40", phase_resolution=0.4, pi_factor=2.0)
VAL = Protocol("VAL_pr60_R3", phase_resolution=0.6, pi_factor=3.0)

JUNG2024 = {p.name: p for p in (CONV, L1, L2, L3, VAL)}


def from_dict(d: dict) -> Protocol:
    return Protocol(**d)
