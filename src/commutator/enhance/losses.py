"""Losses: image fidelity, and the commutator regulariser (fix F1).

Commutator regulariser
----------------------
(relative form by default: divided by the size of the change itself, see commutator_loss)
For an enhancer f and an anatomical change T (a small deformation with local volume
change), the commutator is [f, T](y) = f(T y) - T f(y). If it vanishes, enhancing then
deforming equals deforming then enhancing. A change of anatomy between two scans then
passes through the enhancer unaltered, to first order. The regulariser penalises
|f(T y) - T f(y)| on the degraded *input* y. The same noise realisation is deformed on
both sides, so the noise term cannot reward smoothing.

T is drawn from the same family as the injected atrophy: displacement = grad(psi),
psi = sum of a few Gaussians of random sign. That is, local expansions and contractions
(non-zero divergence) with a sub-voxel amplitude, not rigid shifts, to which a CNN is
already nearly equivariant.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


# ---------------------------------------------------------------------------- fidelity

def _gauss_window(size: int = 11, sigma: float = 1.5, device=None, dtype=None):
    x = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Mean SSIM of (B,1,H,W) images (Wang et al. 2004 constants, 11x11 Gaussian window)."""
    w = _gauss_window(device=x.device, dtype=x.dtype)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mx, my = F.conv2d(x, w), F.conv2d(y, w)
    sxx = F.conv2d(x * x, w) - mx ** 2
    syy = F.conv2d(y * y, w) - my ** 2
    sxy = F.conv2d(x * y, w) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return s.mean()


def fidelity_loss(pred, target, ssim_weight: float = 0.1, data_range: float = 1.0):
    l1 = (pred - target).abs().mean()
    s = ssim(pred, target, data_range)
    return l1 + ssim_weight * (1 - s), {"l1": float(l1.detach()), "ssim": float(s.detach())}


# ---------------------------------------------------------------------------- deformations

def random_volume_change_field(B: int, H: int, W: int, gen: torch.Generator, amp_px=(0.1, 0.5),
                               n_blobs: int = 4, sigma_px=(6.0, 16.0)) -> torch.Tensor:
    """Displacement (B, 2, H, W) in pixels: grad of a random sum of Gaussians, scaled so that
    its maximum magnitude is uniform in ``amp_px``. Non-zero divergence = local volume change."""
    yy = torch.arange(H, dtype=torch.float32).view(1, 1, H, 1)
    xx = torch.arange(W, dtype=torch.float32).view(1, 1, 1, W)
    cy = torch.rand(B, n_blobs, 1, 1, generator=gen) * H
    cx = torch.rand(B, n_blobs, 1, 1, generator=gen) * W
    sg = sigma_px[0] + (sigma_px[1] - sigma_px[0]) * torch.rand(B, n_blobs, 1, 1, generator=gen)
    a = torch.randn(B, n_blobs, 1, 1, generator=gen)
    g = a * torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sg ** 2))
    dy = (-(yy - cy) / sg ** 2 * g).sum(1)
    dx = (-(xx - cx) / sg ** 2 * g).sum(1)
    d = torch.stack([dy, dx], dim=1)
    mag = d.pow(2).sum(1).sqrt().flatten(1).max(1).values.clamp(min=1e-12)
    amp = amp_px[0] + (amp_px[1] - amp_px[0]) * torch.rand(B, generator=gen)
    return d * (amp / mag).view(B, 1, 1, 1)


def warp2d(img: torch.Tensor, disp: torch.Tensor, mode: str = "bicubic") -> torch.Tensor:
    """Pull-back warp of (B,C,H,W) by displacement (B,2,H,W) in pixels: out(p) = img(p + d(p))."""
    B, C, H, W = img.shape
    yy = torch.arange(H, device=img.device, dtype=img.dtype).view(1, H, 1).expand(B, H, W)
    xx = torch.arange(W, device=img.device, dtype=img.dtype).view(1, 1, W).expand(B, H, W)
    sy = yy + disp[:, 0].to(img.dtype)
    sx = xx + disp[:, 1].to(img.dtype)
    grid = torch.stack([2 * sx / (W - 1) - 1, 2 * sy / (H - 1) - 1], dim=-1)
    try:
        return F.grid_sample(img, grid, mode=mode, padding_mode="border", align_corners=True)
    except (NotImplementedError, RuntimeError):
        # some backends (older MPS) lack bicubic grid_sample
        return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


def commutator_loss(model, y: torch.Tensor, ctx: torch.Tensor, disp: torch.Tensor,
                    f_y: torch.Tensor | None = None, relative: bool = True) -> torch.Tensor:
    """Commutator magnitude mean|f(T y) - T f(y)|.

    relative=True divides by mean|T f(y) - f(y)|, the size of the change the deformation
    makes to the output. The ratio is scale-free and reads like 1 - kappa at the pixel
    level: 0 when f passes the change through, 1 when f erases it (f(Ty) = f(y)). The
    denominator is detached, so the network cannot lower the loss by exaggerating changes.
    """
    if f_y is None:
        f_y = model(y, ctx)
    lhs = model(warp2d(y, disp), ctx)
    rhs = warp2d(f_y, disp)
    num = (lhs - rhs).abs().mean()
    if not relative:
        return num
    den = (rhs - f_y).abs().mean().detach().clamp(min=1e-8)
    return num / den
