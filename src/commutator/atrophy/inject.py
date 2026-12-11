"""Controlled, diffeomorphic atrophy injection with an exact volumetric ground truth.

Given a baseline image I0 and its segmentation, produce a (baseline, follow-up)
pair in which a chosen structure (e.g. the left hippocampus) has lost exactly
``atrophy_pct`` percent of its volume, while:

* the deformation is a diffeomorphism (SVF, scaling and squaring, J > 0),
* the lost volume is taken up by neighbouring CSF (ex-vacuo enlargement),
  so the rest of the brain is displaced but not compressed (div v = 0 there),
* the deformation vanishes away from the structure (ROI-local),
* the injected change is *measured* on the final map, not assumed:
  ground truth = integral of the Jacobian determinant over the structure,
  cross-checked against the warped partial-volume label.

Two pairing modes
-----------------
``halfway`` (default)
    Both time points are resampled from I0, half-way in opposite directions:
    baseline = I0 o phi_{+1/2}, follow-up = I0 o phi_{-1/2}. Both images pass
    through the same interpolation, so interpolation blur cannot masquerade as
    change. This is the same reasoning as unbiased within-subject templates in
    longitudinal FreeSurfer (Reuter et al., NeuroImage 2012).
``forward``
    baseline = I0 untouched, follow-up = I0 o phi_{-1}. Only the follow-up is
    interpolated. Kept on purpose as a control: the difference between the two
    modes measures interpolation-asymmetry bias.

Notation: phi_t = exp(t v). The image at time t is I_t(y) = I0(phi_{-t}(y)),
so the structure Omega at time t has volume  integral_Omega J[phi_t](x) dx.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import brentq

from . import field as F


class FoldingError(RuntimeError):
    """The requested change cannot be reached without folding (J <= 0)."""


@dataclass(frozen=True)
class TargetSpec:
    name: str
    labels: tuple[int, ...]
    atrophy_pct: float                                # follow-up / baseline = 1 - atrophy_pct / 100
    compensation_labels: tuple[int, ...] | None = None  # None: whole shell expands

    @property
    def target_ratio(self) -> float:
        return 1.0 - self.atrophy_pct / 100.0


@dataclass
class InjectionConfig:
    mode: str = "halfway"            # "halfway" | "forward"
    shell_mm: float = 3.0            # compensation region: within this distance of the structure
    max_shell_mm: float = 12.0       # widen the CSF search up to this distance ...
    shell_step_mm: float = 1.5
    min_comp_ratio: float = 0.5      # ... until CSF volume >= this x structure volume
    protected_labels: tuple[int, ...] = (18, 54)   # never used as compensation (amygdalae)
    source_sigma_mm: float = 1.0     # smoothing of the divergence source
    roi_margin_mm: float = 24.0      # ROI = bbox(targets) + margin
    poisson_pad_vox: int = 16        # zero padding for the periodic Poisson solve
    image_order: int = 3             # spline order for image resampling
    max_step_vox: float = 0.125      # scaling-and-squaring initial step bound
    compose_order: int = 3           # interpolation order inside scaling and squaring
    rtol: float = 1e-4               # relative tolerance on the achieved volume ratio
    max_sweeps: int = 8              # Gauss-Seidel sweeps over targets
    min_comp_voxels: int = 30        # below this, fall back to the whole shell
    leakage_warn_vox: float = 0.02   # max |u| allowed on the ROI border
    max_gt_uncertainty: float = 0.01 # warn if the two gt measurements differ by >1 % of the change
    max_collateral_pct: float = 0.5  # warn if any non-compensation structure changes more than this
    clip_negative: bool = True       # spline overshoot -> clip at 0 if input is non-negative
    # How the CSF that takes up the lost volume is filled. "advect" (E1): the warp carries
    # intensities, so expanding a partial-volume CSF voxel also expands the tissue in it.
    # "conserve" (E1b): only the targets lose tissue; elsewhere tissue is conserved, as in ex
    # vacuo enlargement, so the volume the CSF gains is pure CSF: I' = c + (I - c) * J, with c the
    # pure-CSF intensity and J the Jacobian of the sampling map (tissue moves as a density).
    compensation_fill: str = "advect"

    def __post_init__(self):
        if self.mode not in ("halfway", "forward"):
            raise ValueError(f"mode must be 'halfway' or 'forward', got {self.mode!r}")
        if self.compensation_fill not in ("advect", "conserve"):
            raise ValueError(f"compensation_fill must be 'advect' or 'conserve', got {self.compensation_fill!r}")


@dataclass
class InjectionResult:
    baseline: np.ndarray
    followup: np.ndarray
    seg_baseline: np.ndarray       # ground-truth labels at each time point (nearest-neighbour warp)
    seg_followup: np.ndarray
    report: dict
    roi: tuple[slice, slice, slice]
    u_sample_baseline: np.ndarray  # displacement used to sample I0 for the baseline (ROI, voxels)
    u_sample_followup: np.ndarray  # displacement used to sample I0 for the follow-up (ROI, voxels)
    pv_baseline: dict = field(default_factory=dict)   # name -> partial-volume ground-truth map
    pv_followup: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _roi_slices(masks: Sequence[np.ndarray], spacing, margin_mm: float):
    union = np.zeros_like(masks[0], dtype=bool)
    for m in masks:
        union |= m
    idx = np.argwhere(union)
    margin = np.ceil(margin_mm / np.asarray(spacing)).astype(int)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + 1 + margin, union.shape)
    clipped = bool(np.any(idx.min(0) - margin < 0) or np.any(idx.max(0) + 1 + margin > union.shape))
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi)), clipped


def _shell(mask: np.ndarray, spacing, shell_mm: float) -> np.ndarray:
    dist = ndi.distance_transform_edt(~mask, sampling=spacing)
    return (dist > 0) & (dist <= shell_mm)


def _compensation_region(m, seg_r, spacing, t: "TargetSpec", cfg: "InjectionConfig", all_targets):
    """Where the lost volume goes.

    1. CSF-like labels (``t.compensation_labels``) within ``shell_mm``; the search
       radius grows in ``shell_step_mm`` steps up to ``max_shell_mm`` until their
       volume reaches ``min_comp_ratio`` x the structure volume. Concentrating the
       expansion in a tiny region gives unphysical local strain.
    2. If that never happens: the CSF found at ``max_shell_mm`` plus all
       non-protected tissue within ``shell_mm`` ("labels+shell").
    3. No compensation labels given: the non-protected shell ("shell").
    Returns (mask, source, radius_mm).
    """
    excluded = all_targets | np.isin(seg_r, cfg.protected_labels) | (seg_r == 0)
    dist = ndi.distance_transform_edt(~m, sampling=spacing)
    near = (dist > 0) & (dist <= cfg.shell_mm) & ~excluded
    if not t.compensation_labels:
        if near.sum() == 0:
            raise ValueError(f"{t.name}: empty compensation shell; increase shell_mm")
        return near, "shell", cfg.shell_mm
    csf = np.isin(seg_r, t.compensation_labels) & ~excluded
    need = cfg.min_comp_ratio * m.sum()
    radius = cfg.shell_mm
    while True:
        comp = csf & (dist > 0) & (dist <= radius)
        if comp.sum() >= max(need, cfg.min_comp_voxels):
            return comp, "labels", radius
        if radius >= cfg.max_shell_mm:
            break
        radius = min(radius + cfg.shell_step_mm, cfg.max_shell_mm)
    comp = comp | near
    if comp.sum() == 0:
        raise ValueError(f"{t.name}: empty compensation region")
    return comp, "labels+shell", radius


def _surface_area_mm2(mask: np.ndarray, spacing) -> float:
    """Surface area via the co-area formula: integral of |grad chi_sigma| ~ area.

    Voxel-face counting overestimates smooth surfaces by up to ~50 % (staircase);
    smoothing the indicator first removes that bias (checked against an ellipsoid
    in the tests).
    """
    spacing = np.asarray(spacing, dtype=np.float64)
    chi = F.gaussian_mm(mask, 1.0, spacing)
    g = np.gradient(chi, *spacing)
    return float(np.sqrt(sum(gi ** 2 for gi in g)).sum() * np.prod(spacing))


def _border_max(u: np.ndarray) -> float:
    mag = np.sqrt((u ** 2).sum(axis=0))
    faces = [mag[0], mag[-1], mag[:, 0], mag[:, -1], mag[:, :, 0], mag[:, :, -1]]
    return float(max(f.max() for f in faces))


def _warp_padded(full: np.ndarray, roi, u_roi: np.ndarray, order: int, pad: int = 6) -> np.ndarray:
    """Warp the ROI of ``full`` using a context margin so spline boundary handling
    never touches voxels whose displacement is non-zero."""
    lo = [max(s.start - pad, 0) for s in roi]
    hi = [min(s.stop + pad, n) for s, n in zip(roi, full.shape)]
    big = full[tuple(slice(a, b) for a, b in zip(lo, hi))]
    u_big = np.zeros((3,) + big.shape)
    inner = tuple(slice(s.start - a, s.stop - a) for s, a in zip(roi, lo))
    u_big[(slice(None),) + inner] = u_roi
    out = F.warp(big.astype(np.float64), u_big, order=order)
    return out[inner]


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------

CSF_LIKE_LABELS = (4, 5, 14, 15, 24, 43, 44)


def _pure_csf_intensity(image: np.ndarray, seg: np.ndarray, fill_labels) -> float:
    """Median intensity of CSF away from tissue: eroded lateral ventricles if there are enough of
    them, else the eroded fill labels, else the fill labels as they are."""
    for labs, erode in (((4, 43), True), (tuple(fill_labels), True), (tuple(fill_labels), False)):
        m = np.isin(seg, labs)
        if erode:
            m = ndi.binary_erosion(m)
        if m.sum() >= 50:
            return float(np.median(image[m]))
    raise ValueError("no CSF voxels to take the pure-CSF intensity from")


def inject_atrophy(image: np.ndarray, seg: np.ndarray, spacing, targets: Sequence[TargetSpec],
                   cfg: InjectionConfig | None = None) -> InjectionResult:
    cfg = cfg or InjectionConfig()
    t_start = time.perf_counter()
    spacing = np.asarray(spacing, dtype=np.float64)
    if image.shape != seg.shape:
        raise ValueError(f"image {image.shape} and seg {seg.shape} must share the grid")
    if not targets:
        raise ValueError("at least one target is required")
    names = [t.name for t in targets]
    if len(set(names)) != len(names):
        raise ValueError("target names must be unique")
    for t in targets:
        if not -50.0 < t.atrophy_pct < 50.0:
            raise ValueError(f"{t.name}: atrophy_pct must be in (-50, 50)")

    voxvol = float(np.prod(spacing))
    full_masks = []
    for t in targets:
        m = np.isin(seg, t.labels)
        if not m.any():
            raise ValueError(f"{t.name}: labels {t.labels} not present in segmentation")
        full_masks.append(m)
    roi, roi_clipped = _roi_slices(full_masks, spacing, cfg.roi_margin_mm)
    seg_r = seg[roi]
    masks = [m[roi] for m in full_masks]
    all_target_vox = np.zeros(seg_r.shape, dtype=bool)
    for m in masks:
        all_target_vox |= m

    # ---- unit fields: one per target, div v_unit ~ -1 inside the structure ----
    unit_fields, comp_masks, comp_info, efficiency = [], [], [], []
    for t, m in zip(targets, masks):
        comp, source, radius = _compensation_region(m, seg_r, spacing, t, cfg, all_target_vox)
        w_t = F.gaussian_mm(m, cfg.source_sigma_mm, spacing)
        w_c = F.gaussian_mm(comp, cfg.source_sigma_mm, spacing)
        # Disjoint supports: without this the (often strongly weighted) expansion
        # tail bleeds into the structure's border voxels and makes them grow.
        w_t *= ~comp
        w_c *= ~m
        # zero net divergence by construction: what the structure loses, CSF gains
        s = -w_t + (w_t.sum() / w_c.sum()) * w_c
        unit_fields.append(F.poisson_gradient_field(s, spacing, pad=cfg.poisson_pad_vox))
        comp_masks.append(comp)
        comp_info.append({"source": source, "search_radius_mm": radius, "voxels": int(comp.sum()),
                          "volume_over_structure": float(comp.sum() / m.sum()),
                          "volume_mm3": float(comp.sum() * voxvol),
                          "labels_present": sorted(int(x) for x in np.unique(seg_r[comp]))})
        efficiency.append(float(-s[m].mean()))  # ~ fraction of unit divergence realised inside

    # ---- forward model: amplitudes -> volume ratios ----
    # Only scalars are cached; the displacement/Jacobian arrays of the last call are
    # kept in `heavy` (caching them for every Brent step costs ~0.5 GB per ROI).
    cache: dict[tuple, dict] = {}
    heavy: dict = {}

    def field_for(c) -> np.ndarray:
        v = np.zeros_like(unit_fields[0])
        for ci, vu in zip(c, unit_fields):
            if ci != 0.0:
                v += ci * vu
        return v

    def evaluate(c, keep: bool = False) -> dict:
        key = tuple(round(float(x), 15) for x in c)
        if key in cache and not keep:
            return cache[key]
        v = field_for(c)
        # Naming: the image at time t is I0 o phi_{-t}, the structure's volume at t is the
        # integral of J[phi_t]. Halfway: baseline t=-1/2, follow-up t=+1/2. Hence the
        # follow-up *volume* uses J[exp(+v/2)] (u_p) while the follow-up *image* is
        # sampled with exp(-v/2) (u_m), and vice versa for the baseline.
        if cfg.mode == "halfway":
            u_p, n_p = F.exp_velocity(+0.5 * v, spacing, cfg.max_step_vox, order=cfg.compose_order)
            u_m, n_m = F.exp_velocity(-0.5 * v, spacing, cfg.max_step_vox, order=cfg.compose_order)
            j_fu, j_bl = F.jacobian_determinant(u_p), F.jacobian_determinant(u_m)
            v_bl = [float(j_bl[m].sum() * voxvol) for m in masks]
        else:
            u_p, n_p = F.exp_velocity(v, spacing, cfg.max_step_vox, order=cfg.compose_order)
            u_m, n_m = None, 0
            j_fu, j_bl = F.jacobian_determinant(u_p), None
            v_bl = [float(m.sum() * voxvol) for m in masks]
        v_fu = [float(j_fu[m].sum() * voxvol) for m in masks]
        jmin = float(j_fu.min()) if j_bl is None else float(min(j_fu.min(), j_bl.min()))
        out = {"ratios": [a / b for a, b in zip(v_fu, v_bl)], "v_bl": v_bl, "v_fu": v_fu,
               "jmin": jmin, "squarings": (n_p, n_m)}
        cache[key] = out
        if keep:
            heavy.update(u_p=u_p, u_m=u_m, j_fu=j_fu, j_bl=j_bl)
        return out

    # ---- calibration: Gauss-Seidel over targets, Brent's method per target ----
    c = [0.0] * len(targets)
    sweeps_done = 0
    active = [i for i, t in enumerate(targets) if t.atrophy_pct != 0.0]
    for sweep in range(cfg.max_sweeps if active else 0):
        sweeps_done = sweep + 1
        for i in active:
            goal = targets[i].target_ratio

            def f(ci, i=i, goal=goal):
                trial = list(c)
                trial[i] = ci
                r = evaluate(trial)
                if r["jmin"] <= 0.0:
                    raise FoldingError(
                        f"{targets[i].name}: folding (J_min={r['jmin']:.3f}) at amplitude {ci:.4g}. "
                        "Increase shell_mm or source_sigma_mm, or request a smaller change.")
                return r["ratios"][i] - goal

            sign = 1.0 if goal < 1.0 else -1.0
            guess = sign * abs(math.log(goal)) / max(efficiency[i], 0.05)
            if c[i] == 0.0:
                lo, hi = 0.0, guess
            else:
                lo, hi = 0.5 * c[i], 1.5 * c[i]
                if f(lo) * f(hi) > 0:
                    lo, hi = 0.0, c[i] * 2.0
            f_lo = f(lo)
            grow = 0
            while f_lo * f(hi) > 0:
                hi *= 2.0
                grow += 1
                if grow > 12:
                    raise RuntimeError(f"{targets[i].name}: could not bracket the amplitude")
            c[i] = brentq(f, lo, hi, xtol=1e-12, rtol=1e-10, maxiter=100)
        r = evaluate(c)
        errs = [abs(r["ratios"][i] / targets[i].target_ratio - 1.0) for i in active]
        if max(errs) <= cfg.rtol:
            break
    n_evals = len(cache)

    final = evaluate(c, keep=True)
    if cfg.mode == "halfway":
        u_bl_sample, u_fu_sample = heavy["u_p"], heavy["u_m"]
    else:
        u_fu_sample, _ = F.exp_velocity(-field_for(c), spacing, cfg.max_step_vox, order=cfg.compose_order)
        u_bl_sample = np.zeros_like(u_fu_sample)

    # ---- resample images and labels ----
    img64 = image.astype(np.float64, copy=False)
    baseline = image.astype(np.float32, copy=True)
    followup = image.astype(np.float32, copy=True)
    if cfg.mode == "halfway":
        baseline[roi] = _warp_padded(img64, roi, u_bl_sample, cfg.image_order)
    followup[roi] = _warp_padded(img64, roi, u_fu_sample, cfg.image_order)

    seg_bl = seg.copy()
    seg_fu = seg.copy()
    seg_bl[roi] = np.rint(F.warp(seg_r.astype(np.float64), u_bl_sample, order=0)).astype(seg.dtype)
    seg_fu[roi] = np.rint(F.warp(seg_r.astype(np.float64), u_fu_sample, order=0)).astype(seg.dtype)

    fill_ref = None
    if cfg.compensation_fill == "conserve":
        # Only the targets lose tissue. Everywhere else in the ROI the tissue fraction moves as a
        # density, so wherever the warp expands (the CSF source, including the 1 mm by which the
        # smoothed source spills past the CSF labels) the gained volume is pure CSF.
        fill_labels = sorted({l for t in targets for l in (t.compensation_labels or ())} or CSF_LIKE_LABELS)
        fill_ref = _pure_csf_intensity(img64, seg, fill_labels)
        target_labels = sorted({l for t in targets for l in t.labels})
        for out_img, out_seg, u in ((baseline, seg_bl, u_bl_sample), (followup, seg_fu, u_fu_sample)):
            jac = F.jacobian_determinant(u)
            view = out_img[roi]
            m = ~np.isin(out_seg[roi], target_labels)
            view[m] = (fill_ref + (view[m].astype(np.float64) - fill_ref) * jac[m]).astype(view.dtype)

    if cfg.clip_negative and float(image.min()) >= 0.0:
        np.maximum(baseline, 0.0, out=baseline)
        np.maximum(followup, 0.0, out=followup)

    # ---- report ----
    j_fu = heavy["j_fu"]
    j_bl = heavy["j_bl"] if heavy["j_bl"] is not None else np.ones_like(j_fu)
    targets_rep = []
    pv_bl_maps, pv_fu_maps = {}, {}
    for i, (t, m) in enumerate(zip(targets, masks)):
        pv_bl = F.warp(m.astype(np.float64), u_bl_sample, order=1)
        pv_fu = F.warp(m.astype(np.float64), u_fu_sample, order=1)
        soft_bl, soft_fu = float(pv_bl.sum() * voxvol), float(pv_fu.sum() * voxvol)
        for store, pv in ((pv_bl_maps, pv_bl), (pv_fu_maps, pv_fu)):
            full = np.zeros(seg.shape, dtype=np.float32)   # the structure lies inside the ROI
            full[roi] = pv
            store[t.name] = full
        # hard labels cannot represent sub-voxel change; reported only to show that
        nn_bl = float((seg_bl[roi][..., None] == np.array(t.labels)).any(-1).sum() * voxvol)
        nn_fu = float((seg_fu[roi][..., None] == np.array(t.labels)).any(-1).sum() * voxvol)
        comp = comp_masks[i]
        j_in_fu, j_in_bl = j_fu[m], j_bl[m]
        area = _surface_area_mm2(m, spacing)
        targets_rep.append({
            "name": t.name,
            "labels": list(t.labels),
            "requested_atrophy_pct": t.atrophy_pct,
            "requested_ratio": t.target_ratio,
            "amplitude": c[i],
            "gt_volume_baseline_mm3": final["v_bl"][i],
            "gt_volume_followup_mm3": final["v_fu"][i],
            "gt_ratio_jacobian": final["ratios"][i],
            "gt_change_pct": 100.0 * (final["ratios"][i] - 1.0),
            "gt_change_logpct": 100.0 * math.log(final["ratios"][i]),
            "ratio_error_rel": final["ratios"][i] / t.target_ratio - 1.0,
            "softlabel_ratio": soft_fu / soft_bl,
            "softlabel_vs_jacobian_rel": (soft_fu / soft_bl) / final["ratios"][i] - 1.0,
            # disagreement of the two measurements, as a fraction of the injected change:
            # the precision of the ground truth itself
            "gt_uncertainty_frac_of_change": (
                abs((soft_fu / soft_bl) - final["ratios"][i]) / abs(1.0 - final["ratios"][i])
                if final["ratios"][i] != 1.0 else 0.0),
            "nn_label_ratio": nn_fu / nn_bl,
            "jacobian_in_structure": {
                "followup_map": [float(j_in_fu.min()), float(j_in_fu.mean()), float(j_in_fu.max())],
                "baseline_map": [float(j_in_bl.min()), float(j_in_bl.mean()), float(j_in_bl.max())],
            },
            "surface_area_mm2": area,
            # lost volume spread over the surface: how far the boundary really moves
            "mean_boundary_shift_mm": abs(final["v_bl"][i] - final["v_fu"][i]) / area,
            "compensation": {**comp_info[i],
                             "volume_ratio": float(j_fu[comp].sum() / j_bl[comp].sum()),
                             "peak_log_jacobian": float(max(np.abs(np.log(j_fu[comp])).max(),
                                                            np.abs(np.log(j_bl[comp])).max()))},
        })

    # change of every other structure, as % of its whole-brain volume. Labels inside a
    # compensation region expand by design ("compensation"); everything else is true
    # collateral change and should stay near zero.
    target_labels = {l for t in targets for l in t.labels}
    comp_labels = {l for ci in comp_info for l in ci["labels_present"]}
    collateral = []
    for lab in np.unique(seg_r):
        lab = int(lab)
        if lab == 0 or lab in target_labels:
            continue
        sel = seg_r == lab
        n_total = int((seg == lab).sum())
        n_roi = int(sel.sum())
        vb = (n_total - n_roi) + float(j_bl[sel].sum())
        vf = (n_total - n_roi) + float(j_fu[sel].sum())
        collateral.append({"label": lab, "change_pct": 100.0 * (vf / vb - 1.0),
                           "role": "compensation" if lab in comp_labels else "collateral",
                           "voxels_in_roi": n_roi, "voxels_total": n_total})
    collateral.sort(key=lambda d: -abs(d["change_pct"]))
    compensation = [d for d in collateral if d["role"] == "compensation"]
    collateral = [d for d in collateral if d["role"] == "collateral"]

    leak = max(_border_max(u_bl_sample), _border_max(u_fu_sample))
    warnings = []
    if leak > cfg.leakage_warn_vox:
        warnings.append(f"displacement on ROI border = {leak:.3g} vox > {cfg.leakage_warn_vox}; "
                        "increase roi_margin_mm")
    if roi_clipped:
        warnings.append("ROI margin clipped by the image border")
    worst = max((abs(d["change_pct"]) for d in collateral), default=0.0)
    if worst > cfg.max_collateral_pct:
        warnings.append(f"a non-compensation structure changed by {worst:.3f} % "
                        f"(> {cfg.max_collateral_pct} %); see collateral_top")
    for tr in targets_rep:
        if tr["gt_uncertainty_frac_of_change"] > cfg.max_gt_uncertainty:
            warnings.append(f"{tr['name']}: Jacobian and partial-volume measurements differ by "
                            f"{100 * tr['gt_uncertainty_frac_of_change']:.2f} % of the change; "
                            "use compose_order=3 or a smaller max_step_vox")
        if tr["compensation"]["source"] == "labels+shell":
            warnings.append(f"{tr['name']}: not enough CSF within {cfg.max_shell_mm} mm; "
                            "surrounding tissue within shell_mm also expands")

    report = {
        "config": asdict(cfg),
        "fill_reference_intensity": fill_ref,
        "spacing_mm": spacing.tolist(),
        "roi": [[s.start, s.stop] for s in roi],
        "targets": targets_rep,
        "jacobian_min": final["jmin"],
        "jacobian_max": float(max(j_fu.max(), j_bl.max())),
        "roi_volume_ratio": float(j_fu.sum() / j_bl.sum()),
        "roi_border_max_displacement_vox": leak,
        "max_displacement_mm_per_map": float(max(
            np.sqrt(((u_bl_sample * spacing.reshape(3, 1, 1, 1)) ** 2).sum(0)).max(),
            np.sqrt(((u_fu_sample * spacing.reshape(3, 1, 1, 1)) ** 2).sum(0)).max())),
        "squarings": list(final["squarings"]),
        "calibration": {"sweeps": sweeps_done, "forward_evaluations": n_evals},
        "collateral_top": collateral[:10],
        "collateral_max_abs_pct": max((abs(d["change_pct"]) for d in collateral), default=0.0),
        "compensation_change": compensation,
        "compensation_max_pct": max((abs(d["change_pct"]) for d in compensation), default=0.0),
        "warnings": warnings,
        "seconds": time.perf_counter() - t_start,
    }
    return InjectionResult(baseline=baseline, followup=followup, seg_baseline=seg_bl,
                           seg_followup=seg_fu, report=report, roi=roi,
                           u_sample_baseline=u_bl_sample, u_sample_followup=u_fu_sample,
                           pv_baseline=pv_bl_maps, pv_followup=pv_fu_maps)


def sham_pair(image: np.ndarray, seg: np.ndarray, ref: InjectionResult, order: int = 3,
              clip_negative: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-change pair with the same resampling history as a real pair.

    Both time points are I0 resampled with the *follow-up* map of ``ref``, so they
    are identical (true change = 0) yet interpolated like every other pair. Use it
    for the 0 % level so that level is not the only un-interpolated one.
    Returns (baseline, followup, seg).
    """
    img64 = image.astype(np.float64, copy=False)
    out = image.astype(np.float32, copy=True)
    out[ref.roi] = _warp_padded(img64, ref.roi, ref.u_sample_followup, order)
    if clip_negative and float(image.min()) >= 0.0:
        np.maximum(out, 0.0, out=out)
    s = seg.copy()
    s[ref.roi] = np.rint(F.warp(seg[ref.roi].astype(np.float64), ref.u_sample_followup, order=0)).astype(seg.dtype)
    return out, out.copy(), s
