"""On-the-fly batched degradation of 2D slices in PyTorch, for training the enhancer.

Same physics as ``commutator.degrade.kspace`` (read that module first). Why a per-slice
2D version is *exact*: every protocol operation acts along PE1 only, and slices hold
(PE1, readout).
* k_max truncation, partial-Fourier masking, the Hamming-weighted phase estimate and the
  POCS window all depend on k1 alone. They are separable from the other axes, so a 3D FFT
  with such a mask equals a per-slice 2D FFT with the same mask.
* White complex noise per k-space sample is white per voxel in the image domain under any
  orthonormal FFT, so its statistics do not depend on 2D vs 3D.
Given the same phase field, the outputs match the numpy 3D model to float32 precision
(``tests/test_enhance.py``). Only the *random* phase and g-map are drawn per slice rather
than per volume.

Random numbers come from a CPU ``torch.Generator`` and are moved to the device, so a seed
gives identical batches on CPU, CUDA and MPS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch
from torch.nn import functional as F

from ..degrade.kspace import DEFAULT_GMAX


@dataclass
class DegradeParams:
    """Per-sample protocol parameters, each a float tensor of shape (B,)."""
    pr: torch.Tensor        # phase resolution (PE1 central fraction)
    pf: torch.Tensor        # partial Fourier fraction along PE1 (POCS reconstruction)
    R: torch.Tensor         # parallel-imaging factor (noise penalty only)
    gmax: torch.Tensor      # peak g-factor
    sigma_k: torch.Tensor   # per-sample k-space noise std (per real component)
    nex: torch.Tensor

    def to(self, device) -> "DegradeParams":
        return DegradeParams(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def repeat_interleave(self, n: int) -> "DegradeParams":
        return DegradeParams(**{f.name: getattr(self, f.name).repeat_interleave(n) for f in fields(self)})

    @property
    def batch(self) -> int:
        return int(self.pr.shape[0])


def gmax_for(R: torch.Tensor) -> torch.Tensor:
    """DEFAULT_GMAX table of the numpy model, with the same smooth fallback."""
    out = 1.0 + 0.25 * (R - 1.0).clamp(min=0) ** 1.3
    for r, g in DEFAULT_GMAX.items():
        out = torch.where(torch.isclose(R, torch.tensor(r, dtype=R.dtype)), torch.full_like(R, g), out)
    return out


# ---------------------------------------------------------------------------- masks

def _k1(H: int, device) -> torch.Tensor:
    return torch.round(torch.fft.fftfreq(H, device=device) * H)


def masks(H: int, p: DegradeParams, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(window, mask), each (B, H, 1) bool: k_max window and acquired samples."""
    k1 = _k1(H, device).view(1, H, 1)
    K1 = (p.pr * H / 2.0).view(-1, 1, 1)
    window = k1.abs() <= K1 + 1e-6
    mask = window & (k1 >= -(2.0 * p.pf.view(-1, 1, 1) - 1.0) * K1 - 1e-6)
    return window, mask


def sampled_fraction(H: int, p: DegradeParams, device) -> torch.Tensor:
    _, m = masks(H, p, device)
    return m.float().mean(dim=(1, 2))


# ---------------------------------------------------------------------------- phase, g-map

def synthetic_phase_2d(B: int, H: int, W: int, gen: torch.Generator, ramp_rad: float = math.pi / 4,
                       smooth_rad: float = 0.5, smooth_px: float = 20.0) -> torch.Tensor:
    """2D analogue of degrade.kspace.synthetic_phase (1 mm pixels), on CPU."""
    u = torch.linspace(-1, 1, H).view(1, H, 1)
    v = torch.linspace(-1, 1, W).view(1, 1, W)
    a = (torch.rand(B, 2, generator=gen) * 2 - 1) * ramp_rad
    phi = a[:, 0].view(B, 1, 1) * u + a[:, 1].view(B, 1, 1) * v
    if smooth_rad > 0:
        z = torch.randn(B, H, W, generator=gen)
        fy = torch.fft.fftfreq(H).view(1, H, 1)
        fx = torch.fft.fftfreq(W).view(1, 1, W)
        kern = torch.exp(-2 * math.pi ** 2 * smooth_px ** 2 * (fy ** 2 + fx ** 2))
        f = torch.fft.ifft2(torch.fft.fft2(z) * kern).real
        f = f / (f.flatten(1).std(dim=1).view(B, 1, 1) + 1e-12)
        phi = phi + smooth_rad * f
    phi = phi + ((torch.rand(B, generator=gen) * 2 - 1) * math.pi).view(B, 1, 1)
    return phi


def gfactor_map_2d(x: torch.Tensor, gmax: torch.Tensor) -> torch.Tensor:
    """Smooth g-map peaking at each slice's intensity centroid, width 0.35 FOV (as numpy)."""
    B, H, W = x.shape
    w = x.clamp(min=0)
    tot = w.sum(dim=(1, 2)).clamp(min=1e-12)
    ii = torch.arange(H, device=x.device, dtype=x.dtype).view(1, H, 1)
    jj = torch.arange(W, device=x.device, dtype=x.dtype).view(1, 1, W)
    ci = (w * ii).sum(dim=(1, 2)) / tot
    cj = (w * jj).sum(dim=(1, 2)) / tot
    empty = w.sum(dim=(1, 2)) <= 0
    ci = torch.where(empty, torch.full_like(ci, (H - 1) / 2), ci)
    cj = torch.where(empty, torch.full_like(cj, (W - 1) / 2), cj)
    r2 = ((ii - ci.view(B, 1, 1)) / (0.35 * H)) ** 2 + ((jj - cj.view(B, 1, 1)) / (0.35 * W)) ** 2
    return 1.0 + (gmax.view(B, 1, 1) - 1.0) * torch.exp(-0.5 * r2)


# ---------------------------------------------------------------------------- reconstruction

def _fft(x):
    return torch.fft.fft2(x, norm="ortho")


def _ifft(x):
    return torch.fft.ifft2(x, norm="ortho")


def pocs(data: torch.Tensor, mask: torch.Tensor, window: torch.Tensor, p: DegradeParams,
         n_iter: int = 8) -> torch.Tensor:
    """Batched POCS partial Fourier along PE1 (dim 1), identical to kspace.pocs_partial_fourier."""
    B, H, W = data.shape
    k1 = _k1(H, data.device).view(1, H, 1)
    K1 = (p.pr * H / 2.0).view(B, 1, 1)
    ks = (2.0 * p.pf.view(B, 1, 1) - 1.0) * K1
    if torch.any(ks < 1.0):
        raise ValueError("partial Fourier leaves no symmetric centre for phase estimation")
    ham = torch.where(k1.abs() <= ks, 0.54 + 0.46 * torch.cos(math.pi * k1 / ks), torch.zeros_like(ks))
    eph = torch.exp(1j * torch.angle(_ifft(data * ham)))
    x = _ifft(data)
    for _ in range(n_iter):
        x = torch.clamp((x * eph.conj()).real, min=0.0) * eph
        X = _fft(x) * window
        X = torch.where(mask, data, X)
        x = _ifft(X)
    return x


def degrade_batch(x: torch.Tensor, p: DegradeParams, gen: torch.Generator, phase: torch.Tensor | None = None,
                  noise: bool = True, return_clean: bool = False, phase_kwargs: dict | None = None) -> dict:
    """x: (B, H, W) real slices, H = PE1, W = readout. Returns magnitudes and noise levels.

    Keys: ``noisy`` (B,H,W), ``clean`` (noise-free degradation, if requested), ``fraction`` (B,),
    ``sigma_img_g1`` (B,): per-channel image noise std where g = 1, the quantity the
    background estimator measures at inference.
    """
    B, H, W = x.shape
    dev = x.device
    p = p.to(dev)
    if phase is None:
        phase = synthetic_phase_2d(B, H, W, gen, **(phase_kwargs or {}))
    phase = phase.to(dev, dtype=x.dtype)
    K = _fft(x.to(torch.complex64) * torch.exp(1j * phase))
    window, mask = masks(H, p, dev)
    use_pocs = (p.pf < 1.0)

    def recon(data):
        out = _ifft(data)
        if torch.any(use_pocs):
            idx = torch.nonzero(use_pocs).flatten()
            sub = DegradeParams(**{f.name: getattr(p, f.name)[idx] for f in fields(p)})
            out = out.clone()
            out[idx] = pocs(data[idx], mask[idx], window[idx], sub)
        return out.abs()

    out = {"fraction": mask.float().mean(dim=(1, 2))}
    if return_clean:
        out["clean"] = recon(torch.where(mask, K, torch.zeros_like(K)))
    if noise:
        s = (p.sigma_k / p.nex.sqrt()).view(B, 1, 1)
        n = torch.complex(torch.randn(B, H, W, generator=gen), torch.randn(B, H, W, generator=gen)).to(dev) * s
        if torch.any(p.R > 1):
            g = gfactor_map_2d(x, torch.where(p.R > 1, p.gmax, torch.ones_like(p.gmax)))
            n = _fft(_ifft(n) * (p.R.sqrt().view(B, 1, 1) * g))
        K = K + n
    out["noisy"] = recon(torch.where(mask, K, torch.zeros_like(K)))
    out["sigma_img_g1"] = p.sigma_k / p.nex.sqrt() * out["fraction"].sqrt() * p.R.sqrt()
    return out


# ---------------------------------------------------------------------------- noise estimate (as at inference)

def estimate_sigma_2d(noisy: torch.Tensor, clean: torch.Tensor, dilate_px: int = 6,
                      min_pixels: int = 500) -> torch.Tensor:
    """Background Rayleigh estimate sqrt(mean(m^2)/2) per sample, the same estimator as
    noise.estimate_noise_sigma (used at inference) applied to 2D slices.

    noisy, clean: (B, S, H, W). The head mask comes from the clean slices (> 10 % of the
    99th percentile, dilated). Conditioning on this *estimate* rather than on the
    simulator's true sigma keeps training consistent with inference, where only the
    estimate exists (AI_BUG_LOG #11). Falls back to NaN when too little background is
    visible; callers replace NaN.
    """
    B = noisy.shape[0]
    flat = clean.flatten(1)
    thr = 0.1 * torch.quantile(flat.float(), 0.99, dim=1).view(B, 1, 1, 1)
    head = (clean > thr).float()
    head = F.max_pool2d(head.flatten(0, 1)[:, None], 2 * dilate_px + 1, stride=1, padding=dilate_px)
    bg = head.view_as(noisy) < 0.5
    bg[..., :2, :] = False
    bg[..., -2:, :] = False
    bg[..., :, :2] = False
    bg[..., :, -2:] = False
    m2 = (noisy ** 2 * bg).flatten(1).sum(1)
    n = bg.flatten(1).sum(1)
    sig = torch.sqrt(m2 / n.clamp(min=1) / 2.0)
    return torch.where(n >= min_pixels, sig, torch.full_like(sig, float("nan")))


# ---------------------------------------------------------------------------- training distribution

@dataclass
class DegradeSampling:
    """Training distribution over protocols (All-in-One style: many degradations, one model)."""
    pr: tuple[float, float] = (0.35, 1.0)
    pf_choices: tuple[float, ...] = (1.0, 0.875, 0.75, 0.625)
    pf_probs: tuple[float, ...] = (0.55, 0.15, 0.15, 0.15)
    R_choices: tuple[float, ...] = (1.0, 2.0, 3.0)
    R_probs: tuple[float, ...] = (0.3, 0.5, 0.2)
    snr_full: tuple[float, float] = (10.0, 60.0)   # WM SNR at full sampling, R = 1
    p_full_strength: float = 0.5                   # P(denoise strength t = 1)


def sample_params(B: int, s: DegradeSampling, wm_level: torch.Tensor, gen: torch.Generator):
    """Draw protocol parameters and denoise strengths. ``wm_level`` (B,) sets the noise
    scale: sigma_k = wm_level / snr, i.e. the WM SNR a fully sampled R=1 scan would have."""
    u = lambda: torch.rand(B, generator=gen)
    pr = s.pr[0] + (s.pr[1] - s.pr[0]) * u()
    pf = torch.tensor(s.pf_choices)[torch.multinomial(torch.tensor(s.pf_probs), B, True, generator=gen)]
    R = torch.tensor(s.R_choices)[torch.multinomial(torch.tensor(s.R_probs), B, True, generator=gen)]
    log_snr = math.log(s.snr_full[0]) + (math.log(s.snr_full[1]) - math.log(s.snr_full[0])) * u()
    sigma_k = wm_level.cpu() / torch.exp(log_snr)
    t = torch.where(u() < s.p_full_strength, torch.ones(B), u())
    p = DegradeParams(pr=pr, pf=pf, R=R, gmax=gmax_for(R), sigma_k=sigma_k, nex=torch.ones(B))
    return p, t


def context_vector(p: DegradeParams, sigma_img: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
    """Contextual input of the network (the All-in-One "contextual data" pathway):
    protocol parameters as written in the DICOM header, the measured noise level, and
    the requested denoising strength. Intensities are normalised, so sigma is relative."""
    return torch.stack([p.pr, p.pf, p.R / 4.0, torch.log(sigma_img.clamp(min=1e-4)), strength], dim=1).float()


CONTEXT_DIM = 5
