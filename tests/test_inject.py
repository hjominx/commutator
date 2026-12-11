"""End-to-end checks of atrophy injection on the digital phantom.

What must hold for E1 to be valid:
  1. the requested volume change is hit (to rtol),
  2. two independent measurements of the change agree (Jacobian integral vs
     warped partial-volume label),
  3. the map is a diffeomorphism and stays local,
  4. nothing else in the brain changes volume beyond a negligible amount,
  5. the pairing mode does what it claims (halfway vs forward, sham pairs).
"""

import math

import numpy as np
import pytest

from commutator import labels as L
from commutator.atrophy import InjectionConfig, TargetSpec, inject_atrophy, sham_pair
from commutator.atrophy import field as F
from commutator.atrophy.inject import _surface_area_mm2
from commutator.phantom import make_phantom

FAST = dict(compose_order=1)


def _targets(a_left, a_right=None):
    a_right = a_left if a_right is None else a_right
    return [TargetSpec("left_hippocampus", (L.LEFT_HIPPOCAMPUS,), a_left, L.LEFT_COMPENSATION),
            TargetSpec("right_hippocampus", (L.RIGHT_HIPPOCAMPUS,), a_right, L.RIGHT_COMPENSATION)]


@pytest.fixture(scope="module")
def phantom():
    return make_phantom()


@pytest.fixture(scope="module")
def res_default(phantom):
    img, seg, sp = phantom
    return inject_atrophy(img, seg, sp, _targets(2.0, 4.0))   # default config, as used in E1


@pytest.fixture(scope="module")
def res_levels(phantom):
    img, seg, sp = phantom
    return {a: inject_atrophy(img, seg, sp, _targets(a), InjectionConfig(**FAST)) for a in (1.0, 4.0)}


# ---------------------------------------------------------------- 1. target accuracy

def test_requested_change_is_hit(res_default):
    for tr in res_default.report["targets"]:
        assert abs(tr["ratio_error_rel"]) <= 1e-4, tr


@pytest.mark.parametrize("a", [1.0, 4.0])
def test_requested_change_is_hit_at_each_level(res_levels, a):
    for tr in res_levels[a].report["targets"]:
        assert abs(tr["ratio_error_rel"]) <= 1e-4
        assert math.isclose(tr["gt_change_logpct"], 100 * math.log(1 - a / 100), rel_tol=1e-3)


# ---------------------------------------------------------------- 2. independent measurements agree

def test_jacobian_and_partial_volume_measurements_agree(res_default):
    for tr in res_default.report["targets"]:
        assert abs(tr["softlabel_vs_jacobian_rel"]) < 1e-4
        assert tr["gt_uncertainty_frac_of_change"] < 0.005   # gt known to within 0.5 % of the change


def test_partial_volume_maps_carry_the_change(res_default, phantom):
    _, _, sp = phantom
    vox = float(np.prod(sp))
    for tr in res_default.report["targets"]:
        bl = res_default.pv_baseline[tr["name"]].sum() * vox
        fu = res_default.pv_followup[tr["name"]].sum() * vox
        assert math.isclose(fu / bl, tr["softlabel_ratio"], rel_tol=1e-6)


def test_hard_labels_cannot_represent_the_change(res_default):
    # a 2-4 % change moves the boundary by ~0.05-0.1 mm: invisible to nearest-neighbour labels.
    # This is why ground truth is the Jacobian / partial-volume measurement, never label counts.
    for tr in res_default.report["targets"]:
        assert tr["mean_boundary_shift_mm"] < 0.2
        assert abs(tr["nn_label_ratio"] - tr["gt_ratio_jacobian"]) > 0.5 * abs(1 - tr["gt_ratio_jacobian"])


# ---------------------------------------------------------------- 3. diffeomorphic and local

def test_no_folding_and_mild_strain(res_default):
    r = res_default.report
    assert r["jacobian_min"] > 0.9 and r["jacobian_max"] < 1.1


def test_atrophy_is_spread_through_the_structure(res_default):
    # follow-up map: every voxel of the hippocampus shrinks (no part grows)
    for tr in res_default.report["targets"]:
        jmin, jmean, jmax = tr["jacobian_in_structure"]["followup_map"]
        assert jmax <= 1.0 + 1e-3 and jmean < 1.0


def test_deformation_is_local(res_default):
    r = res_default.report
    assert r["roi_border_max_displacement_vox"] < 0.02
    assert abs(r["roi_volume_ratio"] - 1.0) < 1e-5     # zero net divergence
    assert all("CSF" in w for w in r["warnings"])   # only the phantom's known CSF shortage


def test_halfway_maps_are_mutual_inverses(res_default):
    r = F.compose(res_default.u_sample_baseline, res_default.u_sample_followup, order=3)
    assert np.sqrt((r ** 2).sum(0)).max() < 1e-3


# ---------------------------------------------------------------- 4. collateral change

def test_neighbours_do_not_change(res_default):
    coll = {d["label"]: d["change_pct"] for d in res_default.report["collateral_top"]}
    for lab in (L.LEFT_AMYGDALA, L.RIGHT_AMYGDALA):
        assert abs(coll.get(lab, 0.0)) < 0.2       # protected: < 0.2 % of its volume
    assert abs(coll.get(2, 0.0)) < 0.1             # white matter


def test_compensation_expands(res_default):
    for tr in res_default.report["targets"]:
        assert tr["compensation"]["volume_ratio"] > 1.0


def test_compensation_is_reported_apart_from_collateral(res_default):
    # IXI002: the temporal horn grew ~4 % by design while the largest true collateral change
    # (ventral DC) was 0.16 %; one mixed number hid that distinction
    r = res_default.report
    assert all(d["role"] == "compensation" for d in r["compensation_change"])
    assert all(d["role"] == "collateral" for d in r["collateral_top"])
    assert r["compensation_max_pct"] > r["collateral_max_abs_pct"]
    assert not any("non-compensation" in w for w in r["warnings"])


def test_intensity_is_not_modulated(res_default, phantom):
    # MRI intensity is a tissue property: warping moves it, never rescales it
    img, seg, _ = phantom
    core = (seg == L.RIGHT_HIPPOCAMPUS)
    from scipy import ndimage as ndi
    core = ndi.binary_erosion(core, iterations=2)
    assert math.isclose(res_default.followup[core].mean(), img[core].mean(), rel_tol=5e-3)
    assert math.isclose(res_default.baseline[core].mean(), img[core].mean(), rel_tol=5e-3)


# ---------------------------------------------------------------- 5. modes and special cases

def test_zero_change_is_identity(phantom):
    img, seg, sp = phantom
    res = inject_atrophy(img, seg, sp, _targets(0.0), InjectionConfig(**FAST))
    assert np.allclose(res.baseline, img, atol=1e-5) and np.allclose(res.followup, img, atol=1e-5)
    for tr in res.report["targets"]:
        assert tr["gt_ratio_jacobian"] == 1.0


def test_halfway_volumes_straddle_the_original(res_default, phantom):
    _, seg, sp = phantom
    vox = float(np.prod(sp))
    for tr, lab in zip(res_default.report["targets"], (L.LEFT_HIPPOCAMPUS, L.RIGHT_HIPPOCAMPUS)):
        v0 = (seg == lab).sum() * vox
        lb = math.log(tr["gt_volume_baseline_mm3"] / v0)
        lf = math.log(tr["gt_volume_followup_mm3"] / v0)
        assert lb > 0 > lf
        assert abs(lb + lf) < 0.05 * abs(lb - lf)   # symmetric around I0 to first order


def test_forward_mode_leaves_baseline_untouched(phantom):
    img, seg, sp = phantom
    res = inject_atrophy(img, seg, sp, _targets(2.0), InjectionConfig(mode="forward"))
    assert np.array_equal(res.baseline, img)
    for tr in res.report["targets"]:
        assert abs(tr["ratio_error_rel"]) <= 1e-4


def test_forward_mode_shows_interpolation_asymmetry(phantom, res_default):
    # AI_BUG_LOG #6. When only the follow-up is resampled, the partial-volume measurement
    # of the change disagrees with the geometric (Jacobian) one by ~2.5 % of the change,
    # independent of the composition order. Resampling both time points (halfway)
    # removes it (< 0.5 %). This is the reason halfway is the E1 default.
    img, seg, sp = phantom
    for order in (1, 3):
        res = inject_atrophy(img, seg, sp, _targets(2.0), InjectionConfig(mode="forward", compose_order=order))
        worst = max(tr["gt_uncertainty_frac_of_change"] for tr in res.report["targets"])
        assert worst > 0.01
        assert any("differ by" in w for w in res.report["warnings"])
    halfway = max(tr["gt_uncertainty_frac_of_change"] for tr in res_default.report["targets"])
    assert halfway < 0.2 * worst


def test_growth_is_supported(phantom):
    img, seg, sp = phantom
    res = inject_atrophy(img, seg, sp, _targets(-2.0), InjectionConfig(**FAST))
    for tr in res.report["targets"]:
        assert abs(tr["ratio_error_rel"]) <= 1e-4 and tr["gt_ratio_jacobian"] > 1.0


def test_anisotropic_voxels():
    img, seg, sp = make_phantom(spacing=(1.0, 1.0, 1.5))
    res = inject_atrophy(img, seg, sp, _targets(3.0), InjectionConfig(**FAST))
    for tr in res.report["targets"]:
        assert abs(tr["ratio_error_rel"]) <= 1e-4
        assert abs(tr["softlabel_vs_jacobian_rel"]) < 5e-4


def test_sham_pair_is_identical_and_resampled(res_default, phantom):
    img, seg, _ = phantom
    bl, fu, s = sham_pair(img, seg, res_default)
    assert np.array_equal(bl, fu)
    assert np.allclose(bl, res_default.followup, atol=1e-6)
    assert not np.allclose(bl, img)           # it went through the interpolator


def test_surface_area_estimate_against_ellipsoid():
    # Knud Thomsen approximation (error < 1.1 %) for semi-axes 6, 18, 8 mm
    a, b, c, p = 6.0, 18.0, 8.0, 1.6075
    exact = 4 * math.pi * (((a * b) ** p + (a * c) ** p + (b * c) ** p) / 3) ** (1 / p)
    sp = (0.5, 0.5, 0.5)
    idx = np.indices((80, 100, 80), dtype=float) * 0.5
    m = (((idx[0] - 20) / a) ** 2 + ((idx[1] - 25) / b) ** 2 + ((idx[2] - 20) / c) ** 2) <= 1
    assert math.isclose(_surface_area_mm2(m, sp), exact, rel_tol=0.03)


# ---------------------------------------------------------------- input validation

def test_missing_label_raises(phantom):
    img, seg, sp = phantom
    with pytest.raises(ValueError, match="not present"):
        inject_atrophy(img, seg, sp, [TargetSpec("x", (999,), 2.0)])


def test_grid_mismatch_raises(phantom):
    img, seg, sp = phantom
    with pytest.raises(ValueError, match="grid"):
        inject_atrophy(img[:-1], seg, sp, _targets(2.0))


def test_bad_mode_raises():
    with pytest.raises(ValueError):
        InjectionConfig(mode="sideways")


# ---------------------------------------------------------------- 6. compensation fill (E1b)

def _pv_sheet_phantom(thickness):
    """Hippocampus beside a thin CSF sheet: the sheet is mostly partial-volume voxels."""
    from scipy import ndimage as ndi
    shape = (72, 72, 64)
    z, y, x = np.indices(shape, dtype=float)
    seg = np.full(shape, 3, np.int32)
    seg[(((z - 36) / 6) ** 2 + ((y - 36) / 16) ** 2 + ((x - 32) / 7) ** 2) <= 1] = L.LEFT_HIPPOCAMPUS
    seg[(z >= 42) & (z < 42 + thickness) & (np.abs(y - 36) < 20) & (np.abs(x - 32) < 12)] = L.CSF
    seg[(z >= 4) & (z < 16) & (y >= 4) & (y < 16) & (x >= 4) & (x < 16)] = L.LEFT_LAT_VENT
    img = np.select([seg == L.LEFT_HIPPOCAMPUS, np.isin(seg, (L.CSF, L.LEFT_LAT_VENT))], [0.74, 0.10], 0.70)
    return ndi.gaussian_filter(img, 0.8).astype(np.float32), seg


def _budget(res, img, seg, c):
    """R = 1 when the lost volume becomes pure CSF and every other label keeps its tissue."""
    roi = res.roi
    gt = sum(t["gt_volume_followup_mm3"] - t["gt_volume_baseline_mm3"] for t in res.report["targets"])
    ih = float(img[roi][seg[roi] == L.LEFT_HIPPOCAMPUS].mean())
    return float(res.followup[roi].astype(float).sum() - res.baseline[roi].astype(float).sum()) / ((ih - c) * gt)


@pytest.mark.parametrize("thickness", [2, 6])
def test_conserve_fill_delivers_the_labelled_tissue_loss(thickness):
    from commutator.atrophy.inject import _pure_csf_intensity
    img, seg = _pv_sheet_phantom(thickness)
    t = [TargetSpec("left_hippocampus", (L.LEFT_HIPPOCAMPUS,), 4.0, (L.LEFT_LAT_VENT, L.CSF))]
    kw = dict(compose_order=1, protected_labels=(), max_shell_mm=8)
    adv = inject_atrophy(img, seg, np.ones(3), t, InjectionConfig(**kw))
    con = inject_atrophy(img, seg, np.ones(3), t, InjectionConfig(compensation_fill="conserve", **kw))
    c = _pure_csf_intensity(img.astype(float), seg, (L.LEFT_LAT_VENT, L.CSF))
    assert con.report["fill_reference_intensity"] == pytest.approx(c)
    r_adv, r_con = _budget(adv, img, seg, c), _budget(con, img, seg, c)
    assert abs(r_con - 1) < 0.08                      # the fill does what it claims, whatever the sheet
    if thickness == 2:
        assert r_adv < 0.75                           # E1's fill under-delivers beside thin CSF
    # the label ground truth and the target's own intensities do not change
    assert con.report["targets"][0]["gt_change_pct"] == pytest.approx(adv.report["targets"][0]["gt_change_pct"])
    core = seg == L.LEFT_HIPPOCAMPUS
    assert np.allclose(con.followup[core], adv.followup[core]) and np.allclose(con.baseline[core], adv.baseline[core])


def test_bad_fill_raises():
    with pytest.raises(ValueError):
        InjectionConfig(compensation_fill="pure")
