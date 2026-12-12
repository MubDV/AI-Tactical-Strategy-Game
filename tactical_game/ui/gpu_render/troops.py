"""The soldiers: simple chamfered blocks, modelled in Blender and saved with their soft shading in models/."""
from __future__ import annotations

import os

import numpy as np

from . import meshes as M
from . import tank as TK

HATS = {"miner": (196, 148, 52), "bomber": (92, 120, 58), "sniper": (92, 120, 58), "scout": (92, 120, 58)}
_data = {}


def troop(kind: str, paint: str) -> M.Geo:
    """One of "miner", "bomber", "sniper", "scout" in a side's colours ("blue" or "red", the same two as the tank)."""
    if kind not in _data:
        _data[kind] = dict(np.load(os.path.join(os.path.dirname(__file__), "models", kind + ".npz")))
    d = _data[kind]
    armour, team = (np.array(M.rgb(*c)) for c in TK.PAINTS[paint][:2])
    hat = np.array(M.rgb(*HATS[kind]))
    C = d["C"].astype(float).copy()                          # fixed colours, or light and dark wear on painted parts
    for role, col in enumerate((team, armour * 0.66, armour * 1.04, hat * 0.75, hat), 1):
        C[d["role"] == role] *= col
    C *= d["shade"][:, None]
    return M.Geo(d["V"], d["N"], np.clip(C, 0, 1.5), d["F"])
