"""Where each E1 image lives, and a unique name for it.

Conditions are written "original", "accel:<protocol>" or "<tag>:<protocol>":

    original          <pairs>/<subject>/a<level>/{baseline,followup}.nii.gz
    accel:<P>         <pairs>/<subject>/a<level>/<P>/{baseline,followup}.nii.gz
    <tag>:<P>         <pairs>/<subject>/a<level>/<P>/<tag>/{baseline,followup}.nii.gz
    mixed:<P>         baseline of accel:conv, follow-up of dl:<P> (no image of its own)

Every image to segment gets the name "<subject>__a<level>__<tag>.<protocol>__<time point>"
("original" has no protocol), so a segmenter that labels its output rows by file name
cannot confuse two images that share the name baseline.nii.gz.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TIMEPOINTS = ("baseline", "followup")
SEP = "__"


@dataclass(frozen=True)
class Condition:
    tag: str                # original, accel, dl, dl_eq, classical, mixed
    protocol: str | None

    @classmethod
    def parse(cls, text: str) -> "Condition":
        if text == "original":
            return cls("original", None)
        tag, sep, protocol = text.partition(":")
        if not sep or not tag or not protocol:
            raise ValueError(f"condition must be 'original' or '<tag>:<protocol>', got {text!r}")
        return cls(tag, protocol)

    def __str__(self) -> str:
        return "original" if self.protocol is None else f"{self.tag}:{self.protocol}"

    @property
    def token(self) -> str:
        return "original" if self.protocol is None else f"{self.tag}.{self.protocol}"

    @property
    def is_derived(self) -> bool:
        return self.tag == "mixed"


def level_dir(pairs_root, subject: str, level: float) -> Path:
    return Path(pairs_root) / subject / f"a{level:g}"


def image_path(pairs_root, subject: str, level: float, cond: Condition, tp: str) -> Path:
    if tp not in TIMEPOINTS:
        raise ValueError(tp)
    if cond.is_derived:
        src = Condition("accel", "conv") if tp == "baseline" else Condition("dl", cond.protocol)
        return image_path(pairs_root, subject, level, src, tp)
    d = level_dir(pairs_root, subject, level)
    if cond.protocol is not None:
        d = d / cond.protocol
        if cond.tag != "accel":
            d = d / cond.tag
    return d / f"{tp}.nii.gz"


def image_name(subject: str, level: float, cond: Condition, tp: str) -> str:
    if cond.is_derived:
        raise ValueError("mixed conditions have no images of their own")
    return SEP.join([subject, f"a{level:g}", cond.token, tp])


def parse_name(name: str) -> dict:
    name = Path(name).name
    for ext in (".nii.gz", ".nii", ".mgz"):
        if name.endswith(ext):
            name = name[: -len(ext)]
    parts = name.split(SEP)
    if len(parts) != 4 or not parts[1].startswith("a"):
        raise ValueError(f"not an E1 image name: {name}")
    subject, lvl, token, tp = parts
    tag, _, protocol = token.partition(".")
    cond = Condition(tag, protocol or None)
    return {"name": name, "subject": subject, "level": float(lvl[1:]), "condition": str(cond), "tp": tp}


def read_subjects(path) -> list[str]:
    """IXI ids ("IXI062") from a list of T1 stems, comments and blank lines skipped."""
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split("-")[0])
    return out


def enumerate_images(pairs_root, subjects, levels, conditions) -> tuple[list[tuple[str, Path]], list[Path]]:
    """-> ([(name, path) of images that exist], [paths that do not exist yet])."""
    found, missing = [], []
    for c in conditions:
        cond = c if isinstance(c, Condition) else Condition.parse(c)
        if cond.is_derived:
            continue
        for s in subjects:
            for lv in levels:
                for tp in TIMEPOINTS:
                    p = image_path(pairs_root, s, lv, cond, tp)
                    (found.append((image_name(s, lv, cond, tp), p)) if p.exists() else missing.append(p))
    return found, missing
