"""The miner: simple chamfered blocks, modelled in Blender and saved with its soft shading in miner.npz."""
from __future__ import annotations

import os

import numpy as np

from . import meshes as M
from . import tank as TK

HAT = (196, 148, 52)
_data = None


def miner(paint: str) -> M.Geo:
    """The miner in a side's colours ("blue" or "red", the same two as the tank)."""
    global _data
    if _data is None:
        _data = dict(np.load(os.path.join(os.path.dirname(__file__), "miner.npz")))
    armour, team = (np.array(M.rgb(*c)) for c in TK.PAINTS[paint][:2])
    hat = np.array(M.rgb(*HAT))
    C = _data["C"].astype(float).copy()                      # fixed colours, or light and dark wear on painted parts
    for role, col in enumerate((team, armour * 0.66, armour * 1.04, hat * 0.75, hat), 1):
        C[_data["role"] == role] *= col
    C *= _data["shade"][:, None]
    return M.Geo(_data["V"], _data["N"], np.clip(C, 0, 1.5), _data["F"])
