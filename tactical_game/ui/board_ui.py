"""The little things drawn over the board: health tags, the selected unit's marker, base-capture pips, aim damage and floating numbers.

They are drawn on the sharp interface layer (see canvas.py) so they use the same soft look as the panels. Positions come from
the renderer, in logical units, the same as before.
"""
from __future__ import annotations

import math

from tactical_game.domain import Side

from . import constants as K
from . import projection as P
from .art import team_palette
from .gamedata import BASES, MAX_HP
from .hud import hp_color

TAG_W, TAG_H = 26, 7
BAR_X, BAR_W, BAR_H = 8, 15.5, 3
PILL = (12, 16, 22, 204)
TRACK = (255, 255, 255, 46)


def draw(c, renderer, state, view, now: float):
    """Everything over the board, drawn in this order: pips, health tags, aim damage, floating numbers."""
    _capture_pips(c, renderer, state)
    for u in state.units:
        _health_tag(c, renderer, u, view, now)
    _aim_damage(c, renderer, state)
    for t in view.texts:
        k = (now - t.t0) / t.life
        if k < 0.0:
            continue
        x, y = t.pos
        y -= 17 * (1 - (1 - k) ** 2)
        alpha = 255 if k <= 0.6 else int(255 * max(0.0, 1 - (k - 0.6) / 0.4))
        c.text(t.text, x, y - 4, t.color, 10, 700, "m", halo=True, alpha=alpha)


def _health_tag(c, r, u, view, now):
    burrow = getattr(r, "_burrow", {})
    if burrow.get(u.id) and u.id in view.slides:
        return                                                     # under the ground
    cx, ty = r.head_screen(u, view, now)
    top = ty - (4 if getattr(r, "gpu", False) else 0)
    hov = view.hover is not None and view.hover == (u.pos.row, u.pos.col) and u.id not in view.slides
    sel = view.selected == u.id
    mx = MAX_HP[u.unit_type]
    frac = max(0.0, min(1.0, u.hp / mx))
    pal = team_palette(u.side)
    c.rrect((cx - TAG_W / 2, top - 2.5, TAG_W, TAG_H), PILL, TAG_H / 2)
    c.circle((cx - TAG_W / 2 + 3.5, top + 1), 2.1, pal["main"])
    bx = cx - TAG_W / 2 + BAR_X
    c.rrect((bx, top - 0.5, BAR_W, BAR_H), TRACK, BAR_H / 2)
    if u.hp > 0:
        c.rrect((bx, top - 0.5, max(BAR_H, BAR_W * frac), BAR_H), hp_color(frac), BAR_H / 2)
    if mx <= 12:                                                   # one tick per hit point
        for i in range(1, mx):
            x = bx + BAR_W * i / mx
            c.line((x, top - 0.5), (x, top + 2.5), (12, 16, 22, 150), 0.5)
    if hov or sel:
        c.text(f"{u.hp}/{mx}", cx, top - 8, K.GLASS_TEXT, 8, 700, "m", halo=True)
    if sel:
        by = top - 21 + round(math.sin(now * 6.0) * 2)
        c.poly([(cx - 5.5, by - 0.5), (cx + 5.5, by - 0.5), (cx, by + 6)], (12, 16, 22, 230))
        c.poly([(cx - 4, by), (cx + 4, by), (cx, by + 4.6)], K.HL_SELECT)


def _capture_pips(c, r, state):
    """Three pips beside each base that fill as the hold count rises (spec 7.6)."""
    for side in (Side.HUMAN, Side.AI):
        base = BASES[side]
        holder = Side.AI if side == Side.HUMAN else Side.HUMAN
        hold = state.capture_progress[0 if holder == Side.HUMAN else 1]
        done = state.base_captured[0 if holder == Side.HUMAN else 1]
        if getattr(r, "gpu", False) and not (hold or done):
            continue
        cx, cy = P.grid_to_screen(*base, 0.0)
        s = max(0.7, P.CAM.tile_px(*base) / 48.0)
        pal = team_palette(holder)
        x0, y0 = cx - 14, cy + 15 * s
        edge = pal["deep"] if not done else (150, 120, 40)
        c.rrect((x0 - 3, y0 - 3, 34, 10), PILL, 5)
        c.rrect((x0 - 3, y0 - 3, 34, 10), (*edge, 255), 5, 0.6)
        for k in range(3):
            filled = done or k < hold
            col = (255, 214, 84) if done else pal["main"]
            c.rrect((x0 + 1 + k * 9.5, y0, 8, 4), col if filled else TRACK, 2)


def _aim_damage(c, r, state):
    for uid, dmg in r._aim_dmg.items():
        u = state.unit(uid)
        if u is None:
            continue
        x, y = P.grid_to_screen(u.pos.row, u.pos.col)
        col = K.HL_DANGER if u.side == Side.HUMAN else (255, 214, 120)
        s = f"-{dmg:.1f}"
        w = c.width(s, 8, 700) + 8
        c.rrect((x - w / 2, y + 7, w, 10), PILL, 5)
        c.text(s, x, y + 12, col, 8, 700, "m")
