"""What the UI currently shows on top of the game state: hover, selection, animations, floating text."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from tactical_game.domain import Unit
from .gamedata import Cell as Pos


@dataclass
class Options:
    """What the highlights show for the selected unit. Cells are (row, col).

    Built from `rules.legal_actions` (through the controller). The UI only draws these and sends the
    chosen action back; it never decides what is legal.
    """
    moves: Dict[Pos, int] = field(default_factory=dict)      # destination -> steps
    attacks: Set[Pos] = field(default_factory=set)
    burrows: Set[Pos] = field(default_factory=set)
    strike: Set[Pos] = field(default_factory=set)            # cells a Bomber may aim an airstrike at
    actions: Dict[Pos, object] = field(default_factory=dict)  # cell -> the legal Action a click there plays


@dataclass
class Slide:
    """A unit gliding along a path of cells (about 0.25 s in total)."""
    path: List[Pos]                       # starts at the origin cell
    t0: float
    duration: float = 0.25

    def position(self, now: float) -> Tuple[float, float]:
        k = min(1.0, max(0.0, (now - self.t0) / self.duration))
        segs = len(self.path) - 1
        if segs <= 0:
            return float(self.path[0][0]), float(self.path[0][1])
        f = k * segs
        i = min(int(f), segs - 1)
        u = f - i
        a, b = self.path[i], self.path[i + 1]
        u = u * u * (3 - 2 * u) if segs == 1 else u          # ease a single step
        return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u

    def done(self, now: float) -> bool:
        return now - self.t0 >= self.duration


@dataclass
class FloatText:
    text: str
    color: tuple
    pos: Tuple[float, float]              # logical screen position
    t0: float
    life: float = 1.0


@dataclass
class Ghost:
    """A unit that was just killed: fades out in place."""
    unit: Unit
    t0: float
    life: float = 0.45


@dataclass
class Flash:
    unit_id: str
    t0: float
    life: float = 0.12


@dataclass
class Strike:
    """An airstrike square that was just hit: outlined and flashed in place."""
    cell: Pos
    t0: float
    life: float = 1.0


@dataclass
class Trail:
    """The last action of one side: a dashed line from the acting unit to its target, shown for about a second."""
    side: object
    src: Pos
    dst: Pos
    t0: float
    life: float = 1.0


@dataclass
class View:
    hover: Optional[Pos] = None
    selected: Optional[str] = None
    options: Optional[Options] = None
    slides: Dict[str, Slide] = field(default_factory=dict)
    texts: List[FloatText] = field(default_factory=list)
    ghosts: List[Ghost] = field(default_factory=list)
    flashes: List[Flash] = field(default_factory=list)
    strikes: List[Strike] = field(default_factory=list)
    trails: List[Trail] = field(default_factory=list)
    last_action: Dict[object, str] = field(default_factory=dict)   # side -> text of that side's last action
    log_t0: float = 0.0
    last_side: object = None
    mode: str = "normal"                 # normal | airstrike (aiming)
    pass_only: bool = False              # the human has nothing to do but pass
    ai_thinking: bool = False
    ai_lines: List[str] = field(default_factory=list)
    result: Optional[object] = None      # GameResult once the match is over
    message: str = ""
    message_kind: str = "info"           # info | warn | error
    message_t0: float = 0.0
    shake_until: float = 0.0
    shake_mag: int = 0

    def say(self, text: str, now: float, kind: str = "info"):
        self.message, self.message_kind, self.message_t0 = text, kind, now

    def prune(self, now: float):
        self.slides = {k: v for k, v in self.slides.items() if not v.done(now)}
        self.texts = [t for t in self.texts if now - t.t0 < t.life]
        self.ghosts = [g for g in self.ghosts if now - g.t0 < g.life]
        self.flashes = [f for f in self.flashes if now - f.t0 < f.life]
        self.strikes = [k for k in self.strikes if now - k.t0 < k.life]
        self.trails = [t for t in self.trails if now - t.t0 < t.life]
