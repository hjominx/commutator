import json

import numpy as np
import pandas as pd
import pytest
import yaml

from commutator.select import load_demographics, main, select_e1

STRATA = [("lt40", 0, 40, 6), ("40to59", 40, 60, 6), ("ge60", 60, 200, 8)]
SITES = ("Guys", "HH", "IOP")


@pytest.fixture(scope="module")
def cohort():
    rng = np.random.default_rng(3)
    stems, rows = [], []
    for i in range(1, 301):
        site = SITES[i % 3]
        stems.append(f"IXI{i:03d}-{site}-{1000 + i:04d}-T1")
        rows.append({"IXI_ID": i, "AGE": float(rng.uniform(20, 86))})
    rows.append({"IXI_ID": 7, "AGE": rows[6]["AGE"]})           # duplicate that agrees
    rows.append({"IXI_ID": 8, "AGE": rows[7]["AGE"] + 5.0})     # duplicate that disagrees
    rows[8]["AGE"] = np.nan                                     # IXI009: no age
    return stems, pd.DataFrame(rows).rename(columns={"IXI_ID": "id", "AGE": "age"})


def test_quota_per_stratum_and_site_balance(cohort):
    stems, demo = cohort
    sel = pd.DataFrame(select_e1(stems, demo, STRATA, SITES, pilot=["IXI002"])["selected"])
    assert sel.groupby("stratum").size().to_dict() == {"lt40": 6, "40to59": 6, "ge60": 8}
    assert sel.site.value_counts().to_dict() == {"Guys": 7, "HH": 7, "IOP": 6}
    ages = dict(zip(demo.id, demo.age))
    for r in sel.itertuples():
        lo, hi = {s[0]: s[1:3] for s in STRATA}[r.stratum]
        assert lo <= ages[int(r.stem[3:6])] < hi


def test_eligibility(cohort):
    stems, demo = cohort
    res = select_e1(stems, demo, STRATA, SITES, pilot=["IXI002"])
    inel = res["ineligible"]
    assert inel["pilot"] == ["IXI002-IOP-1002-T1"]
    assert inel["no_age"] == ["IXI009-Guys-1009-T1"]
    assert inel["conflicting_age"] == ["IXI008-IOP-1008-T1"]
    queued = {st for q in res["order"].values() for lst in q.values() for st in lst}
    assert "IXI007-HH-1007-T1" in queued                       # agreeing duplicate kept


def test_order_does_not_depend_on_input_order(cohort):
    stems, demo = cohort
    a = select_e1(stems, demo, STRATA, SITES)["selected"]
    b = select_e1(stems[::-1], demo.sample(frac=1, random_state=0), STRATA, SITES)["selected"]
    assert a == b
    assert select_e1(stems, demo, STRATA, SITES, seed=1)["selected"] != a


def test_exclusion_is_replaced_by_next_of_same_stratum_and_site(cohort):
    stems, demo = cohort
    base = select_e1(stems, demo, STRATA, SITES)
    victim = base["selected"][14]                               # a ge60 pick
    after = select_e1(stems, demo, STRATA, SITES, exclusions={victim["stem"]: "SynthSeg QC"})
    before_stems = [r["stem"] for r in base["selected"]]
    after_stems = [r["stem"] for r in after["selected"]]
    assert victim["stem"] not in after_stems
    changed = [(b, a) for b, a in zip(before_stems, after_stems) if b != a]
    queue = base["order"][victim["stratum"]][victim["site"]]
    taken = [r["stem"] for r in base["selected"] if r["stratum"] == victim["stratum"]
             and r["site"] == victim["site"]]
    replacement = next(s for s in queue if s not in taken)
    # the stratum/site keeps its count, the newcomer is the next in that queue, nobody else moves
    assert set(after_stems) - set(before_stems) == {replacement}
    assert len(changed) <= sum(r["stratum"] == victim["stratum"] for r in base["selected"])
    assert after["excluded"] == {victim["stem"]: "SynthSeg QC"}


def test_too_few_subjects_raises(cohort):
    stems, demo = cohort
    with pytest.raises(ValueError, match="stratum ge60"):
        select_e1(stems, demo, [("ge60", 60, 200, 500)], SITES)


def test_cli_writes_list_and_record(cohort, tmp_path):
    stems, demo = cohort
    ixi = tmp_path / "ixi"
    ixi.mkdir()
    for s in stems:
        (ixi / f"{s}.nii.gz").write_bytes(b"")
    csv = tmp_path / "demo.csv"
    demo.rename(columns={"id": "IXI_ID", "age": "AGE"}).to_csv(csv, index=False)
    cfg = {"subjects": {"n": 20, "seed": 0, "sites": list(SITES), "strata": [list(s) for s in STRATA],
                        "pilot": ["IXI002"], "exclusions": {}}}
    (tmp_path / "e1.yaml").write_text(yaml.safe_dump(cfg))
    out, rec = tmp_path / "subjects.txt", tmp_path / "sel.json"
    assert main(["--ixi-dir", str(ixi), "--demographics", str(csv), "--config", str(tmp_path / "e1.yaml"),
                 "--out", str(out), "--record", str(rec)]) == 0
    lines = [l for l in out.read_text().splitlines() if not l.startswith("#")]
    assert lines == [r["stem"] for r in json.loads(rec.read_text())["selected"]]
    assert len(lines) == 20 and len(load_demographics(csv)) == len(demo)
