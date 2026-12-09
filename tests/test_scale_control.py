import importlib.util
import math
import stat
import sys
import textwrap
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage as ndi

spec = importlib.util.spec_from_file_location("scale_control",
                                              Path(__file__).parents[1] / "scripts" / "scale_control.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

COLS = ["total intracranial", "left cerebral white matter", "left cerebral cortex", "left lateral ventricle",
        "left thalamus", "left hippocampus", "left amygdala", "csf", "right cerebral white matter",
        "right cerebral cortex", "right lateral ventricle", "right thalamus", "right hippocampus", "right amygdala"]

# stands in for mri_synthseg: every volume is proportional to the image's summed intensity,
# times a sensitivity k on the follow-up's change (k = 1: sees all of it)
FAKE = textwrap.dedent("""\
    #!{python}
    import sys, nibabel as nib, numpy as np
    a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    read = lambda k: open(a[k]).read().split()
    cols = {cols!r}
    for i, o, v, q in zip(read("--i"), read("--o"), read("--vol"), read("--qc")):
        img = nib.load(i)
        s = float(np.asarray(img.dataobj, dtype=np.float64).sum())
        nib.save(nib.Nifti1Image(np.zeros(img.shape, np.int32), img.affine), o)
        name = i.split("/")[-1].replace(".nii.gz", "")
        open(v, "w").write("," + ",".join(cols) + "\\n" + name + "," + ",".join(str(s * (j + 1)) for j in range(len(cols))) + "\\n")
        open(q, "w").write(",general white matter,hippocampus+amygdala\\n" + name + ",0.9,0.85\\n")
""")


def _ball(shape=(48, 48, 48), centre=(24, 22, 25), radius=12.0):
    z, y, x = np.indices(shape, dtype=float)
    d = np.sqrt((z - centre[0]) ** 2 + (y - centre[1]) ** 2 + (x - centre[2]) ** 2)
    return ndi.gaussian_filter((d < radius).astype(float) * 100.0, 1.0)


def test_scaling_changes_volume_by_the_requested_ratio():
    img = _ball()
    s_b, s_f = sc.scales(4.0)
    assert (s_f / s_b) ** 3 == pytest.approx(0.96)
    centre = ndi.center_of_mass(img > 50)
    bl, fu = sc.scale_image(img, centre, s_b), sc.scale_image(img, centre, s_f)
    assert fu.sum() / bl.sum() == pytest.approx(0.96, rel=2e-3)
    assert bl.min() >= 0.0
    assert bl.sum() / img.sum() == pytest.approx(0.96 ** -0.5, rel=2e-3)


def test_run_end_to_end_with_a_fake_segmenter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for subj in ("IXI001", "IXI002"):
        img = _ball()
        aff = np.eye(4)
        (tmp_path / "work/resampled").mkdir(parents=True, exist_ok=True)
        (tmp_path / "work/synthseg").mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(img.astype(np.float32), aff), str(tmp_path / f"work/resampled/{subj}_1mm.nii.gz"))
        nib.save(nib.Nifti1Image((img > 50).astype(np.int32) * 17, aff), str(tmp_path / f"work/synthseg/{subj}_seg.nii.gz"))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/e1_subjects.txt").write_text("IXI001-Guys-0828\nIXI002-Guys-0828\n")
    (tmp_path / "configs/e1_atrophy.yaml").write_text("evaluation:\n  synthseg: {threads: 2, robust: true}\n")
    exe = tmp_path / "fake_synthseg"
    exe.write_text(FAKE.format(python=sys.executable, cols=COLS))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)

    assert sc.main(["run", "--exe", str(exe), "--chunk", "3", "--poll-seconds", "0.05"]) == 0
    out = tmp_path / "work/scale"
    assert len(list((out / "vol").glob("*.csv"))) == 4
    s = (out / "summary.csv").read_text()
    summary = __import__("pandas").read_csv(out / "summary.csv").set_index("structure")
    assert summary.loc["hippocampi", "injected_logpct"] == pytest.approx(100 * math.log(0.96))
    for g in sc.STRUCTURES:                      # the fake sees the whole change everywhere
        assert summary.loc[g, "ratio"] == pytest.approx(1.0, abs=0.01), (g, s)
    # resumable: a second run makes and segments nothing new
    assert sc.main(["run", "--exe", str(exe), "--poll-seconds", "0.05"]) == 0
    from commutator.e1.segment import read_log
    assert read_log(out).images.tolist() == [3, 1]       # two chunks, none added by the rerun
