"""FreeSurfer / SynthSeg label IDs used in this project.

IDs follow FreeSurferColorLUT.txt, which SynthSeg also uses.
Only the structures that E1 touches are listed; extend as needed.
"""

from __future__ import annotations

LEFT_HIPPOCAMPUS = 17
RIGHT_HIPPOCAMPUS = 53
LEFT_AMYGDALA = 18
RIGHT_AMYGDALA = 54
LEFT_INF_LAT_VENT = 5      # temporal horn of the lateral ventricle
RIGHT_INF_LAT_VENT = 44
LEFT_LAT_VENT = 4
RIGHT_LAT_VENT = 43
CSF = 24
BACKGROUND = 0

# CSF-like compartments that are allowed to expand when the hippocampus shrinks
# (ex-vacuo enlargement of the temporal horn is the classic radiological sign).
LEFT_COMPENSATION = (LEFT_INF_LAT_VENT, LEFT_LAT_VENT, CSF)
RIGHT_COMPENSATION = (RIGHT_INF_LAT_VENT, RIGHT_LAT_VENT, CSF)

NAMES = {
    LEFT_HIPPOCAMPUS: "left hippocampus",
    RIGHT_HIPPOCAMPUS: "right hippocampus",
    LEFT_AMYGDALA: "left amygdala",
    RIGHT_AMYGDALA: "right amygdala",
    LEFT_INF_LAT_VENT: "left inferior lateral ventricle",
    RIGHT_INF_LAT_VENT: "right inferior lateral ventricle",
    LEFT_LAT_VENT: "left lateral ventricle",
    RIGHT_LAT_VENT: "right lateral ventricle",
    CSF: "csf",
}
