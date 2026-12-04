"""Slice-stack sampling from prepared volumes (see prep.py).

Every sample is a pure function of (seed, index): which subject, which slice, which
intensity jitter. A training run is therefore reproducible, and resuming from a
checkpoint continues the same sample sequence. Degradation happens later, on the
training device, in batches (torch_degrade.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def center_fit(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Centre-crop or zero-pad the last two axes to ``size``."""
    out = np.zeros(a.shape[:-2] + tuple(size), dtype=a.dtype)
    src, dst = [], []
    for n, m in zip(a.shape[-2:], size):
        if n >= m:
            s = (n - m) // 2
            src.append(slice(s, s + m))
            dst.append(slice(0, m))
        else:
            d = (m - n) // 2
            src.append(slice(0, n))
            dst.append(slice(d, d + n))
    out[(..., *dst)] = a[(..., *src)]
    return out


class SliceStacks(torch.utils.data.Dataset):
    def __init__(self, prepared_dir, ids: list[str], k: int = 1, size=(256, 256), seed: int = 0,
                 scale_jitter: float = 0.1, min_head_frac: float = 0.05, length: int = 10 ** 9):
        self.dir = Path(prepared_dir)
        self.ids = list(ids)
        if not self.ids:
            raise ValueError("no subjects")
        self.k, self.size, self.seed, self.jitter, self.length = k, tuple(size), seed, scale_jitter, length
        self.vols, self.meta, self.slices = [], [], []
        for sid in self.ids:
            vol = np.load(self.dir / f"{sid}.npy", mmap_mode="r")
            mask = np.load(self.dir / f"{sid}_mask.npy", mmap_mode="r")
            meta = json.loads((self.dir / f"{sid}.json").read_text())
            frac = np.asarray(mask).reshape(mask.shape[0], -1).mean(1)
            ok = np.flatnonzero(frac >= min_head_frac)
            ok = ok[(ok >= k) & (ok < vol.shape[0] - k)]
            if ok.size == 0:
                raise ValueError(f"{sid}: no usable slices")
            self.vols.append(vol)
            self.meta.append(meta)
            self.slices.append(ok)

    def __len__(self):
        return self.length

    def sample(self, index: int, subject: int | None = None, slice_index: int | None = None, jitter: bool = True):
        rng = np.random.default_rng([self.seed, index])
        s = int(rng.integers(len(self.ids))) if subject is None else subject
        j = int(rng.choice(self.slices[s])) if slice_index is None else slice_index
        stack = np.asarray(self.vols[s][j - self.k:j + self.k + 1], dtype=np.float32)
        stack = center_fit(stack, self.size)
        g = float(1.0 + rng.uniform(-self.jitter, self.jitter)) if jitter else 1.0
        return {"stack": torch.from_numpy(stack * g), "wm_level": torch.tensor(self.meta[s]["wm_level"] * g),
                "subject": s, "slice": j}

    def __getitem__(self, index: int):
        return self.sample(index)


def collate(samples: list[dict]) -> dict:
    return {"stack": torch.stack([s["stack"] for s in samples]),
            "wm_level": torch.stack([s["wm_level"] for s in samples]),
            "subject": [s["subject"] for s in samples], "slice": [s["slice"] for s in samples]}
