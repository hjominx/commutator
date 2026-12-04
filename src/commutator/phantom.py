"""Deterministic digital brain phantom for testing the injection pipeline.

Geometry is defined in millimetres, so the same anatomy can be rasterised at any
(anisotropic) voxel spacing. Sizes are chosen to be in the realistic range:
hippocampus ~3.6 mL per side, temporal horn ~0.3 mL, amygdala ~0.9 mL.
This is a test object, not an anatomical model.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import labels as L

INTENSITY = {
    0: 0.0,
    L.CSF: 0.15,
    2: 1.00,                     # left cerebral white matter
    3: 0.70,                     # left cerebral cortex
    L.LEFT_HIPPOCAMPUS: 0.74,
    L.RIGHT_HIPPOCAMPUS: 0.74,
    L.LEFT_AMYGDALA: 0.72,
    L.RIGHT_AMYGDALA: 0.72,
    L.LEFT_INF_LAT_VENT: 0.12,
    L.RIGHT_INF_LAT_VENT: 0.12,
}


def _ellipsoid(coords_mm, center, semi):
    x, y, z = coords_mm
    return (((x - center[0]) / semi[0]) ** 2 + ((y - center[1]) / semi[1]) ** 2
            + ((z - center[2]) / semi[2]) ** 2) <= 1.0


def make_phantom(spacing=(1.0, 1.0, 1.0), fov_mm=(128.0, 128.0, 100.0), texture=0.03, seed=0):
    """Return (image float32, seg int32, spacing ndarray)."""
    spacing = np.asarray(spacing, dtype=float)
    shape = tuple(int(round(f / s)) for f, s in zip(fov_mm, spacing))
    idx = np.indices(shape, dtype=float)
    coords = [idx[a] * spacing[a] for a in range(3)]
    c = np.asarray(fov_mm) / 2.0

    seg = np.zeros(shape, dtype=np.int32)
    brain_semi = np.array([56.0, 56.0, 42.0])
    seg[_ellipsoid(coords, c, brain_semi + 3.0)] = L.CSF
    seg[_ellipsoid(coords, c, brain_semi)] = 3                  # cortex
    seg[_ellipsoid(coords, c, brain_semi - 4.0)] = 2            # white matter

    for side, (hip, amy, vent) in {
        -1: (L.LEFT_HIPPOCAMPUS, L.LEFT_AMYGDALA, L.LEFT_INF_LAT_VENT),
        +1: (L.RIGHT_HIPPOCAMPUS, L.RIGHT_AMYGDALA, L.RIGHT_INF_LAT_VENT),
    }.items():
        hc = c + np.array([side * 24.0, 4.0, 0.0])
        seg[_ellipsoid(coords, hc + np.array([side * 7.0, 0.0, 6.0]), (2.5, 14.0, 2.5))] = vent
        seg[_ellipsoid(coords, hc + np.array([0.0, -24.0, 0.0]), (6.0, 6.0, 6.0))] = amy
        seg[_ellipsoid(coords, hc, (6.0, 18.0, 8.0))] = hip

    image = np.zeros(shape, dtype=np.float64)
    for lab, val in INTENSITY.items():
        image[seg == lab] = val
    # smooth tissue boundaries a little (partial volume) and add smooth texture
    image = ndi.gaussian_filter(image, sigma=0.6 / spacing)
    if texture > 0:
        rng = np.random.default_rng(seed)
        tex = ndi.gaussian_filter(rng.standard_normal(shape), sigma=1.5 / spacing)
        tex /= tex.std()
        image += texture * tex * (seg > 0)
    image = np.clip(image, 0.0, None).astype(np.float32)
    return image, seg, spacing
