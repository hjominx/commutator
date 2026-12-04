"""Enhancers under test (weeks 2-3).

* ``surrogate``   : DICOM-domain conditional U-Net, a reduced replication of
                    Jeong et al. 2024 (degradation parameters as auxiliary input).
* ``surrogate_eq``: same network trained with the deformation-equivariance
                    regulariser  || f(D(T x)) - T f(D(x)) ||  (fix F1).
* ``classical``   : BM4D / non-local means at matched SNR gain (control E3).

Contract
--------
enhance(image, spacing, meta) -> image (same grid, float32), deterministic.
"""

from __future__ import annotations


def enhance(image, spacing, meta, method: str):
    raise NotImplementedError("weeks 2-3")
