import importlib.util
import json
from pathlib import Path

import pandas as pd
import yaml

spec = importlib.util.spec_from_file_location("f1_select", Path(__file__).parents[1] / "scripts" / "f1_select.py")
f1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f1)


def _run(d: Path, weight, psnr_by_iter, finished=True):
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump({"loss": {"eq_weight": weight}}))
    rows = [{"iter": it, "protocol": p, "psnr_out": v + (1.0 if p == "conv" else 0.0)}
            for it, v in psnr_by_iter.items() for p in ("conv",) + f1.ACCEL]
    pd.DataFrame(rows).to_csv(d / "val.csv", index=False)
    if finished:
        (d / "final.pt").write_bytes(b"")
    return d


def test_largest_passing_weight_is_chosen_and_conv_is_ignored(tmp_path):
    dl = _run(tmp_path / "dl", 0.0, {1000: 30.0, 2000: 30.86})
    runs = [_run(tmp_path / "w1.0", 1.0, {1000: 28.68}),
            _run(tmp_path / "w0.3", 0.3, {1000: 29.55}),
            _run(tmp_path / "w0.1", 0.1, {1000: 30.40, 2000: 30.30}),      # best 30.40, within 0.5 dB
            _run(tmp_path / "w0.03", 0.03, {1000: 30.80})]                 # passes too, but smaller
    res = f1.select(dl, runs)
    assert abs(res["threshold_psnr"] - 30.36) < 1e-9
    assert res["chosen"]["eq_weight"] == 0.1 and res["chosen"]["best_iter"] == 1000
    assert [c["passes"] for c in res["candidates"]] == [False, False, True, True]


def test_unfinished_runs_are_ignored_and_no_pass_exits_3(tmp_path):
    dl = _run(tmp_path / "dl", 0.0, {1000: 30.86})
    a = _run(tmp_path / "w0.3", 0.3, {1000: 29.55})
    _run(tmp_path / "w0.1", 0.1, {1000: 30.80}, finished=False)
    out = tmp_path / "sel.json"
    assert f1.main(["--dl", str(dl), "--runs", str(a), str(tmp_path / "w0.1"), "--out", str(out)]) == 3
    assert json.loads(out.read_text())["chosen"] is None
