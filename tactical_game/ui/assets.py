"""Q3: the asset manifest and the two lookups the rest of the UI can use.

All art is drawn by code, so `assets/manifest.json` mostly records where each asset comes from and
under what licence. If an entry ever names a file (`"file": "tiles/grass.png"`), `validate_manifest()`
reports it when it is missing, and the lookups below fall back to a lettered shape instead of crashing.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import pygame

from tactical_game.domain import Direction, Side, Terrain, UnitType

from . import art_terrain as T
from . import constants as K
from . import font
from .gamedata import LETTERS, NAMES
from .gfx import new_surface, shade

ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
MANIFEST_PATH = os.path.join(ASSET_DIR, "manifest.json")
REQUIRED_KEYS = ("id", "kind", "what", "file", "source", "licence")


def load_manifest(path: str = MANIFEST_PATH) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["assets"]


def validate_manifest(manifest: Optional[List[dict]] = None, root: str = ASSET_DIR) -> List[str]:
    """Problems with the manifest: a missing file, or an entry without a source and licence. Empty list = all good."""
    try:
        entries = manifest if manifest is not None else load_manifest()
    except (OSError, ValueError, KeyError) as err:
        return [f"manifest unreadable: {err}"]
    problems = []
    for e in entries:
        absent = [k for k in REQUIRED_KEYS if k not in e]
        if absent:
            problems.append(f"{e.get('id', '?')}: missing keys {', '.join(absent)}")
            continue
        if e["file"] and not os.path.isfile(os.path.join(root, e["file"])):
            problems.append(f"{e['id']}: missing file {e['file']}")
    return problems


def fallback_sprite(letter: str, side: Side, size: int = 32) -> pygame.Surface:
    """What is drawn when a picture cannot be made: a team-coloured shape with the unit's letter."""
    team = K.HUMAN if side == Side.HUMAN else K.AI
    s = new_surface(size, size)
    box = pygame.Rect(2, 2, size - 4, size - 4)
    if side == Side.HUMAN:
        pygame.draw.ellipse(s, team["main"], box)
        pygame.draw.ellipse(s, shade(team["main"], 0.6), box, 2)
    else:
        pygame.draw.rect(s, team["main"], box)
        pygame.draw.rect(s, shade(team["main"], 0.6), box, 2)
    label = font.render(letter, (255, 255, 255), 1, (0, 0, 0))
    s.blit(label, label.get_rect(center=(size // 2, size // 2)))
    return s


class AssetManager:
    """Cached, nearest-neighbour-scaled pictures for tiles and units, built from `Art` (or the fallback shape)."""

    def __init__(self, art=None):
        self.art = art
        self.problems = validate_manifest()
        self._tiles: Dict[tuple, pygame.Surface] = {}
        self._units: Dict[tuple, pygame.Surface] = {}

    @staticmethod
    def _fit(surf: pygame.Surface, size: Optional[Tuple[int, int]]) -> pygame.Surface:
        if size is None or tuple(size) == surf.get_size():
            return surf
        return pygame.transform.scale(surf, (int(size[0]), int(size[1])))          # nearest neighbour keeps pixels sharp

    def get_tile(self, terrain: Terrain, variant: int = 0, size: Optional[Tuple[int, int]] = None) -> pygame.Surface:
        key = (terrain, variant, tuple(size) if size else None)
        if key not in self._tiles:
            kind = "rock" if terrain == Terrain.WALL else "forest" if terrain == Terrain.COVER else "grass"
            try:
                surf = T.make_ground_tile(kind, variant % 2, (variant // 2) % 4)
            except Exception:                                                         # a broken asset must not stop the game
                surf = fallback_sprite(kind[0].upper(), Side.HUMAN, K.TW)
            self._tiles[key] = self._fit(surf, size)
        return self._tiles[key]

    def get_unit_sprite(self, utype: UnitType, side: Side, facing: Direction = Direction.E,
                        size: Optional[Tuple[int, int]] = None) -> pygame.Surface:
        key = (utype, side, facing, tuple(size) if size else None)
        if key not in self._units:
            try:
                if self.art is None:
                    raise LookupError("no art")
                surf = self.art.unit(utype, side, facing)[0]
            except Exception:
                surf = fallback_sprite(LETTERS[utype], side, 32)
            self._units[key] = self._fit(surf, size)
        return self._units[key]


def asset_list_text(manifest: Optional[List[dict]] = None) -> str:
    """The list of every asset with its source and licence (also written to ASSETS.md)."""
    rows = ["# Assets", "", "Every picture and font in the game. Nothing is downloaded or installed: apart from the logo and app icon, all of it is drawn by code at start-up.", "",
            "| Asset | What | Source | Licence |", "| --- | --- | --- | --- |"]
    for e in manifest if manifest is not None else load_manifest():
        rows.append(f"| {e['id']} | {e['what']} | {e['source']} | {e['licence']} |")
    return "\n".join(rows) + "\n"
