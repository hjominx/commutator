import json
import os
import stat
import sys
import textwrap

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import yaml

from commutator.e1 import analyze, layout, quality, segment
from commutator.e1.layout import Condition

LEVELS = [0, 1, 2, 4]
CONDS = ["original", "accel:conv", "accel:L3_pr40", "dl:L3_pr40", "classical:L3_pr40", "dl_eq:L3_pr40",
         "dl:conv", "dl:L1_pr60", "dl:L2_pr50", "dl:VAL_pr60_R3"]


def _config(tmp_path, chunk=3):
    cfg = {"levels_pct": LEVELS,
           "evaluation": {"structures": ["left_hippocampus", "right_hippocampus"],
                          "exploratory_structures": ["left_amygdala"],
                          "primary_protocol": "L3_pr40", "conditions": CONDS, "exploratory_conditions": [],
                          "mixed": {"protocols": ["L3_pr40"]},
                          "hf_protocols": ["conv", "L1_pr60", "L2_pr50", "L3_pr40", "VAL_pr60_R3"],
                          "equivalence_margin": 0.05, "snr_match_tolerance": 0.05, "psnr_drop_max_db": 0.5,
                          "e1_tertile_n": 4, "annual_atrophy_pct": {"ad": 4.66, "control": 1.41},
                          "bootstrap": {"n": 300, "seed": 0},
                          "synthseg": {"robust": True, "threads": 2, "chunk": chunk, "qc_threshold": 0.65}}}
    p = tmp_path / "e1.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


# ------------------------------------------------------------------ layout
def test_names_round_trip_and_paths(tmp_path):
    c = Condition.parse("dl_eq:L3_pr40")
    name = layout.image_name("IXI062", 4.0, c, "followup")
    assert name == "IXI062__a4__dl_eq.L3_pr40__followup"
    assert layout.parse_name(name + ".nii.gz") == {"name": name, "subject": "IXI062", "level": 4.0,
                                                   "condition": "dl_eq:L3_pr40", "tp": "followup"}
    root = tmp_path / "pairs"
    assert layout.image_path(root, "IXI062", 2, Condition.parse("original"), "baseline") == \
        root / "IXI062/a2/baseline.nii.gz"
    assert layout.image_path(root, "IXI062", 2, Condition.parse("accel:conv"), "baseline") == \
        root / "IXI062/a2/conv/baseline.nii.gz"
    assert layout.image_path(root, "IXI062", 2, c, "baseline") == root / "IXI062/a2/L3_pr40/dl_eq/baseline.nii.gz"
    mixed = Condition.parse("mixed:L3_pr40")
    assert layout.image_path(root, "IXI062", 0, mixed, "baseline") == root / "IXI062/a0/conv/baseline.nii.gz"
    assert layout.image_path(root, "IXI062", 0, mixed, "followup") == \
        root / "IXI062/a0/L3_pr40/dl/followup.nii.gz"
    with pytest.raises(ValueError):
        Condition.parse("dl")


def test_reads_synthseg_csv_with_blank_first_header(tmp_path):
    # header and row as FreeSurfer 8.2.0 mri_synthseg wrote them on IXI062 (first real chunk)
    p = tmp_path / "v.csv"
    p.write_text(",total intracranial,left hippocampus,right hippocampus\n"
                 "IXI062__a0__original__baseline,1595087.0,4446.614,4296.002\n")
    from commutator.segment.synthseg import read_volumes
    v = read_volumes(p)
    assert list(v.index) == ["IXI062__a0__original__baseline"]
    assert list(v.columns) == ["tiv", "left_hippocampus", "right_hippocampus"]
    q = tmp_path / "IXI062__a0__original__baseline.csv"
    q.write_text(",general white matter,hippocampus+amygdala\nIXI062__a0__original__baseline,0.8542,0.8697\n")
    (tmp_path / "qc").mkdir()
    q.rename(tmp_path / "qc" / q.name)
    rep = segment.qc_report(tmp_path, ["IXI062"], 0.65)
    assert rep.status[0] == "ok" and rep.min_qc[0] == pytest.approx(0.8542)


def test_read_subjects_skips_comments(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("# header\nIXI062-Guys-0740-T1\n\nIXI276-HH-1840-T1\n")
    assert layout.read_subjects(p) == ["IXI062", "IXI276"]


# ------------------------------------------------------------------ segmentation runner
def _img(path, value, shape=(6, 6, 6)):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.full(shape, value, np.float32), np.eye(4)), str(path))


FAKE = textwrap.dedent("""\
    #!{python}
    # stands in for mri_synthseg with text-file inputs: volume = 1000 x the image's mean intensity
    import sys, nibabel as nib, numpy as np
    a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    read = lambda k: open(a[k]).read().split()
    drop = {drop}
    for k, (i, o, v, q) in enumerate(zip(read("--i"), read("--o"), read("--vol"), read("--qc"))):
        img = nib.load(i)
        m = float(np.asarray(img.dataobj).mean())
        nib.save(nib.Nifti1Image(np.zeros(img.shape, np.int32), img.affine), o)
        if k == drop:
            continue
        name = i.split("/")[-1].replace(".nii.gz", "")
        open(v, "w").write("subject,total intracranial,left hippocampus,right hippocampus,left amygdala\\n"
                           f"{{name}},1500000,{{1000 * m}},{{1100 * m}},{{900 * m}}\\n")
        open(q, "w").write("subject,general white matter\\n" f"{{name}},0.9\\n")
    sys.exit(1 if drop >= 0 else 0)
""")


def _fake_exe(tmp_path, drop=-1):
    p = tmp_path / f"fake_synthseg_{drop}"
    p.write_text(FAKE.format(python=sys.executable, drop=drop))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def test_segment_runner_maps_rows_resumes_and_rejects_short_chunks(tmp_path):
    cfg = _config(tmp_path, chunk=3)
    root = tmp_path / "pairs"
    subj = tmp_path / "subjects.txt"
    subj.write_text("IXI001-Guys-0001-T1\n")
    for lv in LEVELS:
        _img(root / f"IXI001/a{lv}/baseline.nii.gz", 1.0 + lv)
        _img(root / f"IXI001/a{lv}/followup.nii.gz", 2.0 + lv)
    out = tmp_path / "seg"
    common = ["--pairs", str(root), "--subjects", str(subj), "--config", str(cfg), "--out", str(out),
              "--only", "original"]
    # a segmenter that loses a row: the chunk is not counted
    assert segment.main(common + ["--exe", _fake_exe(tmp_path, drop=1)]) == 1
    assert segment.done_names(out) == {"IXI001__a0__original__baseline", "IXI001__a1__original__baseline"}
    assert segment.main(common + ["--exe", _fake_exe(tmp_path)]) == 0
    vols = analyze.load_volumes(out)
    assert len(vols) == 8 and vols.name.is_unique
    r = vols.set_index("name").loc["IXI001__a4__original__followup"]
    assert r.left_hippocampus == pytest.approx(6000.0) and r.level == 4.0 and r.condition == "original"
    log = pd.read_csv(out / "chunks.csv")
    assert list(log.ok) == [False, True, True]          # 6 images left after the failed chunk
    rep = segment.qc_report(out, ["IXI001", "IXI999"], 0.65)
    assert list(rep.status) == ["ok", "not segmented"] and rep.min_qc[0] == pytest.approx(0.9)
    assert segment.qc_report(out, ["IXI001"], 0.95).status[0] == "FAIL"
    # nothing left: a rerun does no work
    n_before = len(log)
    assert segment.main(common + ["--exe", _fake_exe(tmp_path)]) == 0
    assert len(pd.read_csv(out / "chunks.csv")) == n_before


# ------------------------------------------------------------------ analysis on synthetic volumes
KAPPA = {"original": 1.0, "accel:conv": 0.99, "accel:L3_pr40": 0.95, "classical:L3_pr40": 0.95,
         "dl_eq:L3_pr40": 0.97, "dl:conv": 0.98, "dl:L1_pr60": 0.90, "dl:L2_pr50": 0.85, "dl:VAL_pr60_R3": 0.93}
DL_L3 = {"low": 0.70, "high": 0.90}            # attenuation larger in small hippocampi (H-E)
UCE = {"conv": 0.0, "VAL_pr60_R3": 0.010, "L1_pr60": 0.018, "L2_pr50": 0.043, "L3_pr40": 0.088}
SCALE = {"dl": 2.0}                            # dl volumes 2 log% larger: a protocol-switch bias (H-B)


@pytest.fixture(scope="module")
def synthetic_study(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("study")
    rng = np.random.default_rng(7)
    n = 12
    subjects = [f"IXI{100 + i:03d}" for i in range(n)]
    (tmp / "subjects.txt").write_text("\n".join(f"{s}-Guys-0000-T1" for s in subjects) + "\n")
    frac = np.linspace(0.0020, 0.0030, n)                       # hippocampus / TIV, ascending
    rows = []
    for s, f in zip(subjects, frac):
        sd = tmp / "pairs" / s
        sd.mkdir(parents=True)
        group = "low" if f < np.quantile(frac, 0.5) else "high"
        inj, deg = [], []
        for lv in LEVELS:
            for h in ("left_hippocampus", "right_hippocampus"):
                gt = 100 * np.log1p(-lv / 100) * (1 + rng.normal(0, 0.01)) if lv else 0.0
                inj.append({"structure": h, "requested_atrophy_pct": float(lv), "gt_change_logpct": gt})
            for p, u in UCE.items():
                if lv:
                    deg.append({"subject": s, "level_pct": float(lv), "protocol": p,
                                "uce_change": u * (1 + rng.normal(0, 0.02))})
        inj = pd.DataFrame(inj)
        inj.to_csv(sd / "injection_summary.csv", index=False)
        pd.DataFrame(deg).to_csv(sd / "degrade_summary.csv", index=False)
        (tmp / "volumes").mkdir(exist_ok=True)
        pd.DataFrame([{"subject": s, "total intracranial": 1.5e6, "left hippocampus": f * 1.5e6,
                       "right hippocampus": f * 1.5e6}]).to_csv(tmp / "volumes" / f"{s}_orig.csv", index=False)
        v0 = {"left_hippocampus": f * 1.5e6, "right_hippocampus": f * 1.5e6 * 1.05, "left_amygdala": 1600.0}
        for c in CONDS:
            k = DL_L3[group] if c == "dl:L3_pr40" else KAPPA[c]
            scale = SCALE.get(c.split(":")[0], 0.0)
            for lv in LEVELS:
                for tp in ("baseline", "followup"):
                    row = {"subject": layout.image_name(s, lv, Condition.parse(c), tp)}
                    for h, v in v0.items():
                        g = inj[(inj.structure == h) & (inj.requested_atrophy_pct == lv)].gt_change_logpct
                        change = k * float(g.iloc[0]) if (tp == "followup" and len(g)) else 0.0
                        row[h.replace("_", " ")] = v * np.exp((scale + change + rng.normal(0, 0.15)) / 100)
                    rows.append(row)
    (tmp / "seg" / "vol").mkdir(parents=True)
    for r in rows:                                             # one CSV per image, as cmt-segment writes
        pd.DataFrame([r]).to_csv(tmp / "seg" / "vol" / f"{r['subject']}.csv", index=False)
    cfg = _config(tmp)
    out = tmp / "results"
    assert analyze.main(["--pairs", str(tmp / "pairs"), "--seg", str(tmp / "seg"), "--volumes",
                         str(tmp / "volumes"), "--subjects", str(tmp / "subjects.txt"), "--config", str(cfg),
                         "--out", str(out), "--no-quality"]) == 0
    return out


def test_kappa_recovered(synthetic_study):
    kap = pd.read_csv(synthetic_study / "kappa.csv").set_index("condition")
    for c, k in KAPPA.items():
        assert kap.loc[c, "kappa"] == pytest.approx(k, abs=0.05), c   # SE ~ 0.015
    assert kap.loc["dl:L3_pr40", "kappa"] == pytest.approx(0.8, abs=0.05)
    assert kap.loc["original", "kappa_lo"] < 1.0 < kap.loc["original", "kappa_hi"]
    assert kap.loc["original", "n_obs"] == 12 * 2 * 4
    # MDC95 of the sham pairs: two independent errors of SD 0.15 -> 1.96 * 0.15 * sqrt(2)
    assert kap.loc["original", "mdc95"] == pytest.approx(1.96 * 0.15 * np.sqrt(2), rel=0.35)


def test_hypothesis_decisions(synthetic_study):
    h = json.loads((synthetic_study / "hypotheses.json").read_text())
    assert h["H-A"]["decision"] == "supported" and h["H-A"]["value"] == pytest.approx(0.2, abs=0.06)
    assert h["H-C"]["decision"] == "supported"
    assert h["H-D"]["decision"] == "supported"
    assert h["H-E"]["decision"] == "supported" and h["H-E"]["value"] == pytest.approx(0.2, abs=0.06)
    assert h["H-F"]["value"] == pytest.approx(1.0) and h["H-F"]["decision"] == "supported"
    hb = h["H-B"][0]
    assert hb["condition"] == "mixed:L3_pr40" and hb["bias"] == pytest.approx(2.0, abs=0.15)
    assert hb["value"] == pytest.approx(abs(hb["bias"]) + hb["mdc95"])
    assert not hb["exceeds_one_year_ad"]
    assert "H-A" in (synthetic_study / "summary.md").read_text()


def test_decide_rules():
    assert analyze.decide(0.2, (0.1, 0.3), 0.05) == "supported"
    assert analyze.decide(0.02, (0.01, 0.03), 0.05) == "detectable but negligible; equivalent within ±0.05"
    assert analyze.decide(0.0, (-0.02, 0.03), 0.05) == "no detectable difference; equivalent within ±0.05"
    assert analyze.decide(0.0, (-0.2, 0.2), 0.05) == "no detectable difference"
    assert analyze.decide(-0.1, (-0.2, -0.05), 0.05) == "opposite direction"


# ------------------------------------------------------------------ image quality on sham pairs
def test_nema_snr_and_quality_table(tmp_path):
    rng = np.random.default_rng(0)
    shape = (24, 24, 24)
    clean = np.full(shape, 100.0, np.float32)
    labels = np.zeros(shape, np.int32)
    labels[4:20, 4:20, 4:12] = 2
    labels[4:20, 4:20, 12:20] = 41
    root = tmp_path / "pairs"
    lv = root / "IXI001" / "a0"

    def save(arr, rel):
        _img(lv / rel, 0)
        nib.save(nib.Nifti1Image(arr.astype(np.float32 if arr.dtype != np.int32 else np.int32), np.eye(4)),
                 str(lv / rel))

    save(labels, "gtseg_baseline.nii.gz")
    save(clean, "baseline.nii.gz")
    for tag, sd in (("accel", 10.0), ("dl", 5.0), ("dl_eq", 5.2), ("classical", 5.0)):
        sub = "L3_pr40" if tag == "accel" else f"L3_pr40/{tag}"
        for tp in ("baseline", "followup"):
            save(clean + rng.normal(0, sd, shape), f"{sub}/{tp}.nii.gz")
    q = quality.quality_table(root, ["IXI001"], ["L3_pr40"]).set_index("tag")
    assert q.loc["accel", "snr"] == pytest.approx(10.0, rel=0.08)
    assert q.loc["dl", "snr_gain"] == pytest.approx(2.0, rel=0.1)
    assert q.loc["dl", "psnr"] - q.loc["accel", "psnr"] == pytest.approx(20 * np.log10(2), abs=0.3)
    m = analyze.h_c_match(q.reset_index(), "L3_pr40", 0.05)
    b = analyze.h_d_bound(q.reset_index(), "L3_pr40", 0.5, 0.05)
    assert m["ok"] and b["ok"] and b["psnr_drop_db"] == pytest.approx(20 * np.log10(5.2 / 5.0), abs=0.2)


STALLING = textwrap.dedent("""\
    #!{python}
    # stands in for a SynthSeg call that hangs after its first image, once
    import os, sys, time, nibabel as nib, numpy as np
    a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    read = lambda k: open(a[k]).read().split()
    flag = "{flag}"
    for k, (i, o, v, q) in enumerate(zip(read("--i"), read("--o"), read("--vol"), read("--qc"))):
        if k == 1 and not os.path.exists(flag):
            open(flag, "w").close()
            time.sleep(300)
        img = nib.load(i)
        m = float(np.asarray(img.dataobj).mean())
        nib.save(nib.Nifti1Image(np.zeros(img.shape, np.int32), img.affine), o)
        name = i.split("/")[-1].replace(".nii.gz", "")
        open(v, "w").write("subject,total intracranial,left hippocampus,right hippocampus\\n"
                           f"{{name}},1500000,{{1000 * m}},{{1100 * m}}\\n")
        open(q, "w").write("subject,general white matter\\n" f"{{name}},0.9\\n")
""")


def test_segment_watchdog_kills_a_stalled_call_and_finishes(tmp_path):
    import time
    cfg = _config(tmp_path, chunk=3)
    root = tmp_path / "pairs"
    subj = tmp_path / "subjects.txt"
    subj.write_text("IXI001-Guys-0001-T1\n")
    for lv in LEVELS:
        _img(root / f"IXI001/a{lv}/baseline.nii.gz", 1.0 + lv)
        _img(root / f"IXI001/a{lv}/followup.nii.gz", 2.0 + lv)
    exe = tmp_path / "stalling_synthseg"
    exe.write_text(STALLING.format(python=sys.executable, flag=tmp_path / "stalled_once"))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    out = tmp_path / "seg"
    t0 = time.perf_counter()
    assert segment.main(["--pairs", str(root), "--subjects", str(subj), "--config", str(cfg), "--out", str(out),
                         "--only", "original", "--exe", str(exe), "--stall-minutes", "0.03",
                         "--poll-seconds", "0.2"]) == 0
    assert time.perf_counter() - t0 < 60                       # the 300 s hang was cut short
    assert len(segment.done_names(out)) == 8
    log = pd.read_csv(out / "chunks.csv")
    assert bool(log.stalled.iloc[0]) and int(log.done.iloc[0]) == 1
    assert log.ok.iloc[1:].astype(bool).all()


def test_chunk_log_written_in_the_old_layout_is_read_and_migrated(tmp_path):
    # the Mac's log on 2026-12-08: 13 rows in the 7-column layout, then one 9-column row
    out = tmp_path / "seg"
    out.mkdir()
    old = "chunk,images,seconds,ok,returncode,missing,command\n" + "".join(
        f"{i},40,3000.0,True,0,0,mri_synthseg --i x\n" for i in range(12))
    old += "12,10,1234.0,True,0,0,False,10,mri_synthseg --i y\n"
    (out / "chunks.csv").write_text(old)
    assert segment._next_chunk_id(out) == 13
    assert segment.seconds_per_image(out) > 0
    segment._append_log(out, {"chunk": 13, "images": 10, "seconds": 900.0, "ok": True, "returncode": 0,
                              "missing": 0, "stalled": False, "done": 10, "command": "c"})
    df = pd.read_csv(out / "chunks.csv")
    assert list(df.columns) == segment.LOG_KEYS and list(df.chunk) == list(range(14))
    assert int(df.done.iloc[0]) == 40 and int(df.done.iloc[12]) == 10


def _fs_csv(path, name, cols, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("," + ",".join(cols) + "\n" + name + "," + ",".join(f"{v:g}" for v in values) + "\n")


def test_technical_screen_flags_only_a_broken_segmentation(tmp_path):
    vcols = ["total intracranial", "left hippocampus", "right hippocampus", "csf"]
    qcols = ["general white matter", "hippocampus+amygdala"]
    good = {"original": (1668849.2, 4791.1, 4601.3), "dl.L3_pr40": (1669180.2, 4590.8, 4435.6)}
    for tp in ("baseline", "followup"):
        for tok, (tiv, lh, rh) in good.items():
            n = f"IXI063__a4__{tok}__{tp}"
            _fs_csv(tmp_path / "vol" / f"{n}.csv", n, vcols, [tiv, lh, rh, 230000])
            _fs_csv(tmp_path / "qc" / f"{n}.csv", n, qcols, [0.79, 0.85])
    bad = "IXI063__a4__dl.L3_pr40__baseline"          # the 2026-12-08 failure, as SynthSeg wrote it
    _fs_csv(tmp_path / "vol" / f"{bad}.csv", bad, vcols, [298033.75, 0.0, 0.0, 141949.27])
    _fs_csv(tmp_path / "qc" / f"{bad}.csv", bad, qcols, [0.0465, 0.0312])

    scr = segment.technical_screen(tmp_path).set_index("name")
    flagged = scr[scr.flag != ""]
    assert list(flagged.index) == [bad]
    assert "QC 0.031" in flagged.loc[bad, "flag"] and "TIV ratio 0.179" in flagged.loc[bad, "flag"]
    assert "hippocampus 0" in flagged.loc[bad, "flag"]
    assert scr.loc["IXI063__a4__dl.L3_pr40__followup", "tiv_ratio"] == pytest.approx(1669180.2 / 1668849.2)
    (tmp_path / "s.txt").write_text("IXI063\n")
    args = ["--screen", "--out", str(tmp_path), "--config", str(_config(tmp_path)), "--subjects", str(tmp_path / "s.txt")]
    assert segment.main(args) == 1                       # a flagged image makes the command fail
    assert (tmp_path / "screen.csv").exists()
    for d in ("vol", "qc"):
        (tmp_path / d / f"{bad}.csv").unlink()
    assert segment.main(args) == 0
