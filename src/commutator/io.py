"""NIfTI I/O with the geometry checks this project relies on."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np


@dataclass
class Volume:
    data: np.ndarray
    affine: np.ndarray
    header: nib.Nifti1Header

    @property
    def spacing(self) -> np.ndarray:
        return voxel_spacing(self.affine)


def voxel_spacing(affine: np.ndarray) -> np.ndarray:
    """Physical voxel size (mm) per array axis.

    Uses the column norms of the 3x3 part of the affine, so it stays correct for
    oblique acquisitions where header zooms and the affine can disagree.
    """
    return np.linalg.norm(np.asarray(affine, dtype=float)[:3, :3], axis=0)


def load(path: str | Path, dtype=np.float32) -> Volume:
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"{path}: expected a 3D volume, got shape {data.shape}")
    if dtype is not None:
        data = data.astype(dtype, copy=False)
    return Volume(data=data, affine=img.affine.copy(), header=img.header.copy())


def load_labels(path: str | Path) -> Volume:
    vol = load(path, dtype=None)
    rounded = np.rint(vol.data)
    if not np.allclose(vol.data, rounded):
        raise ValueError(f"{path}: label map contains non-integer values")
    vol.data = rounded.astype(np.int32)
    return vol


def save(data: np.ndarray, like: Volume, path: str | Path, dtype=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = data if dtype is None else data.astype(dtype)
    hdr = like.header.copy()
    hdr.set_data_dtype(arr.dtype)
    # scl_slope/inter from the source header would silently rescale float output
    hdr["scl_slope"] = np.nan
    hdr["scl_inter"] = np.nan
    nib.save(nib.Nifti1Image(arr, like.affine, hdr), str(path))


def check_same_grid(a: Volume, b: Volume, atol: float = 1e-4) -> None:
    """Image and segmentation must share the voxel grid.

    SynthSeg segments at 1 mm isotropic. Run it with ``--resample`` and use the
    resampled image it writes, otherwise this check fails.
    """
    if a.data.shape != b.data.shape:
        raise ValueError(
            f"grid mismatch: shapes {a.data.shape} vs {b.data.shape}. "
            "Use the image resampled by SynthSeg (--resample)."
        )
    if not np.allclose(a.affine, b.affine, atol=atol):
        raise ValueError("grid mismatch: affines differ. Use the image resampled by SynthSeg (--resample).")


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
