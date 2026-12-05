"""Thin wrapper around FreeSurfer's ``mri_synthseg`` (stand-in for proprietary volumetry software).

Flags used: --i, --o, --vol, --resample, --robust, --threads, --cpu.
Check them against ``mri_synthseg --help`` of your FreeSurfer version on the first
real run; the CSV parser is deliberately tolerant about header spelling.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

# column names SynthSeg writes -> canonical keys used in this project
_ALIASES = {
    "left hippocampus": "left_hippocampus",
    "right hippocampus": "right_hippocampus",
    "left amygdala": "left_amygdala",
    "right amygdala": "right_amygdala",
    "left inferior lateral ventricle": "left_inf_lat_vent",
    "right inferior lateral ventricle": "right_inf_lat_vent",
    "left lateral ventricle": "left_lat_vent",
    "right lateral ventricle": "right_lat_vent",
    "total intracranial": "tiv",
}


def build_command(inp, out, vol_csv=None, resample=None, robust=True, threads=4, cpu=True,
                  exe="mri_synthseg") -> list[str]:
    cmd = [exe, "--i", str(inp), "--o", str(out)]
    if vol_csv:
        cmd += ["--vol", str(vol_csv)]
    if resample:
        cmd += ["--resample", str(resample)]
    if robust:
        cmd.append("--robust")
    if threads:
        cmd += ["--threads", str(threads)]
    if cpu:
        cmd.append("--cpu")
    return cmd


def run(inp, out, vol_csv=None, resample=None, robust=True, threads=4, cpu=True,
        exe="mri_synthseg", check=True) -> subprocess.CompletedProcess:
    if shutil.which(exe) is None:
        raise FileNotFoundError(
            f"{exe} not found. Install FreeSurfer >= 7.3 and source SetUpFreeSurfer.sh.")
    cmd = build_command(inp, out, vol_csv, resample, robust, threads, cpu, exe)
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def _canon(col: str) -> str:
    c = re.sub(r"\s+", " ", col.strip().lower())
    return _ALIASES.get(c, c.replace(" ", "_"))


def read_volumes(csv_path) -> pd.DataFrame:
    """Return one row per input image, columns in canonical snake_case (mm^3)."""
    df = pd.read_csv(csv_path)
    first = df.columns[0]
    if str(first).startswith("Unnamed") and not pd.api.types.is_numeric_dtype(df[first]):
        df = df.rename(columns={first: "subject"})    # FreeSurfer 8.2 leaves this header blank
    df.columns = [_canon(c) for c in df.columns]
    if "subject" in df.columns:
        df["subject"] = df["subject"].astype(str).map(lambda s: Path(s).name)
        df = df.set_index("subject")
    return df
