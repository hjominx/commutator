"""Select the held-out subjects of the confirmatory study C1 (PREREGISTRATION_C1.md).

E1's rule (age strata, site round-robin, fixed SHA-256 order), with every subject the enhancer
was trained or validated on, the 20 E1 subjects and the pilot made ineligible. Only file names
and the demographics table are read; no image is opened.

    python scripts/select_heldout.py --ixi-dir ~/data/IXI-T1 --demographics work/IXI.xls
    python scripts/select_heldout.py ... --exclude IXI123:qc    # a pre-registered replacement
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from commutator.select import _as_id, load_demographics, select_e1


def ineligible_ids(cfg: dict) -> set[int]:
    ex = cfg["subjects"]["exclude_from"]
    split = json.loads(Path(ex["split"]).read_text())
    stems = list(split["train"]) + list(split["val"])
    for lst in ex.get("lists", []):
        stems += [l.strip() for l in Path(lst).read_text().splitlines() if l.strip() and not l.startswith("#")]
    return {_as_id(s) for s in stems} | {_as_id(i) for i in ex.get("ids", [])}


def select(stems, demo, cfg, replaced: dict) -> dict:
    sc = cfg["subjects"]
    never = ineligible_ids(cfg)
    exclusions = {i: "seen in training, validation, E1 or the pilot" for i in never}
    exclusions.update(replaced)
    res = select_e1(stems, demo, [tuple(s) for s in sc["strata"]], tuple(sc["sites"]), int(sc["seed"]),
                    (), exclusions)
    res["excluded"] = {str(k): v for k, v in replaced.items()}
    res["n_never_eligible"] = len(never)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ixi-dir", required=True)
    ap.add_argument("--demographics", required=True)
    ap.add_argument("--config", default="configs/c1_confirm.yaml")
    ap.add_argument("--exclude", nargs="*", default=[], help="IXInnn:reason, pre-registered exclusions to replace")
    ap.add_argument("--out", default="configs/c1_subjects.txt")
    ap.add_argument("--record", default="configs/c1_selection.json")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    stems = sorted(p.name[:-7] for p in Path(a.ixi_dir).expanduser().glob("IXI*-T1.nii.gz"))
    replaced = {_as_id(x.split(":")[0]): (x.split(":", 1)[1] if ":" in x else "excluded") for x in a.exclude}
    res = select(stems, load_demographics(a.demographics), cfg, replaced)
    n = int(cfg["subjects"]["n"])
    if len(res["selected"]) != n:
        raise SystemExit(f"selected {len(res['selected'])}, config says {n}")
    chosen = [r["stem"] for r in res["selected"]]
    k = int(cfg["subjects"]["advect_subset"])
    # the C2 subset keeps the strata in proportion: the first n_stratum * k / n picked in each stratum
    sub = []
    for label, _, _, m in cfg["subjects"]["strata"]:
        picked = [r["stem"] for r in res["selected"] if r["stratum"] == label]
        sub += picked[:round(m * k / n)]
    if len(sub) != k:
        raise SystemExit(f"advect subset has {len(sub)} subjects, config says {k}")
    Path(a.out).write_text("# C1 held-out subjects, written by scripts/select_heldout.py; do not edit\n" + "\n".join(chosen) + "\n")
    Path(a.out).with_name("c1_advect_subjects.txt").write_text(
        f"# C1: {k} subjects, strata in proportion, that also get an E1 (advect) injection for C2\n" + "\n".join(sub) + "\n")
    Path(a.record).write_text(json.dumps(res, indent=1) + "\n")
    counts = pd.DataFrame(res["selected"]).groupby(["stratum", "site"], sort=False).size()
    print(f"{len(stems)} T1 files; never eligible {res['n_never_eligible']}; replaced {len(replaced)}; selected {len(chosen)}")
    print(counts.unstack(fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
