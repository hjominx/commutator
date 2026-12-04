"""2.5D U-Net with a contextual-data pathway (FiLM), a reduced replication of the design
described in Jeong et al. 2024 (arXiv:2405.03684): one network for many degradations, with
acquisition parameters and the requested noise reduction fed in as context.

* Input: (B, S, H, W), S = 2k+1 adjacent slices (H = PE1, W = readout); output: the
  centre slice (B, 1, H, W).
* Residual: output = centre + head(features). The head is zero-initialised, so an
  untrained network is exactly the identity. Tests and the identity baseline rely on this.
* Context: an MLP embeds the context vector once; every conv block owns a zero-initialised
  linear map to per-channel (scale, shift), applied as h * (1 + scale) + shift after
  normalisation.
* Any H, W: inputs are reflect-padded to a multiple of 2^depth and cropped back.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class FiLMBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb: int, groups: int = 8):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(min(groups, cout), cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(min(groups, cout), cout)
        self.film = nn.Linear(emb, 4 * cout)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        s1, b1, s2, b2 = self.film(e)[:, :, None, None].chunk(4, dim=1)
        h = F.silu(self.n1(self.c1(x)) * (1 + s1) + b1)
        h = self.n2(self.c2(h)) * (1 + s2) + b2
        return F.silu(h + self.skip(x))


class ContextUNet(nn.Module):
    def __init__(self, in_slices: int = 3, base: int = 32, depth: int = 4, ctx_dim: int = 5, emb: int = 64):
        super().__init__()
        if in_slices % 2 != 1:
            raise ValueError("in_slices must be odd (centre slice is predicted)")
        self.in_slices, self.depth = in_slices, depth
        self.embed = nn.Sequential(nn.Linear(ctx_dim, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
        chans = [base * 2 ** i for i in range(depth)]
        self.enc = nn.ModuleList()
        c = in_slices
        for ch in chans:
            self.enc.append(FiLMBlock(c, ch, emb))
            c = ch
        self.mid = FiLMBlock(c, c, emb)
        self.dec = nn.ModuleList()
        for ch in reversed(chans[:-1]):
            self.dec.append(FiLMBlock(c + ch, ch, emb))
            c = ch
        self.head = nn.Conv2d(c, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        B, S, H, W = x.shape
        if S != self.in_slices:
            raise ValueError(f"expected {self.in_slices} slices, got {S}")
        m = 2 ** (self.depth - 1)
        ph, pw = (-H) % m, (-W) % m
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        e = self.embed(ctx)
        skips = []
        h = xp
        for i, blk in enumerate(self.enc):
            h = blk(h, e)
            if i < len(self.enc) - 1:
                skips.append(h)
                h = F.avg_pool2d(h, 2)
        h = self.mid(h, e)
        for blk in self.dec:
            h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
            h = blk(torch.cat([h, skips.pop()], dim=1), e)
        out = xp[:, S // 2:S // 2 + 1] + self.head(h)
        return out[:, :, :H, :W]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
