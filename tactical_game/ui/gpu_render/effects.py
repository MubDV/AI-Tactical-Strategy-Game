"""Sparks, smoke, tracers, blasts and dust: everything that flies in the GPU picture.

Each thing is scheduled once, with the time it starts, and its place at any later moment is worked out from that; there is
no stepping, so a slow frame never changes what happens. World coordinates are the renderer's (x East, y North, z up,
one unit per tile).
"""
from __future__ import annotations

import math
import random

import numpy as np

GLOW, SMOKE = 0.0, 1.0
MAX_ITEMS = 2400


class P:
    __slots__ = ("p", "v", "t0", "life", "s0", "s1", "c0", "c1", "kind", "gravity", "drag", "tail")

    def __init__(self, p, v, t0, life, s0, s1, c0, c1=None, kind=GLOW, gravity=0.0, drag=0.0, tail=0.0):
        self.p, self.v, self.t0, self.life = np.array(p, float), np.array(v, float), t0, life
        self.s0, self.s1, self.c0, self.c1 = s0, s1, c0, c0 if c1 is None else c1
        self.kind, self.gravity, self.drag, self.tail = kind, gravity, drag, tail


class Bolt:
    """Something that flies from a to b: a shell, a bullet, a rocket or a bomb, drawn as a bright streak."""
    __slots__ = ("a", "b", "t0", "dur", "arc", "width", "length", "colour")

    def __init__(self, a, b, t0, dur, width, length, colour, arc=0.0):
        self.a, self.b = np.array(a, float), np.array(b, float)
        self.t0, self.dur, self.arc, self.width, self.length, self.colour = t0, max(dur, 1e-3), arc, width, length, colour

    def at(self, k):
        q = self.a + (self.b - self.a) * k
        q[2] += self.arc * 4.0 * k * (1.0 - k)
        return q


class Effects:
    def __init__(self, seed=3):
        self.rnd = random.Random(seed)
        self.parts, self.bolts, self.beams, self.rings, self.shakes = [], [], [], [], []

    def clear(self):
        self.parts, self.bolts, self.beams, self.rings, self.shakes = [], [], [], [], []

    # ------------------------------------------------------------ building blocks
    def _dir(self, up=0.0, spread=1.0):
        r = self.rnd
        a = r.uniform(0, math.tau)
        z = r.uniform(-0.3, 1.0) * spread + up
        h = math.sqrt(max(0.0, 1.0 - min(1.0, z * z)))
        return np.array((math.cos(a) * h, math.sin(a) * h, z))

    def flash(self, at, t, size, colour=(3.4, 2.2, 0.9), life=0.14):
        self.parts.append(P(at, (0, 0, 0), t, life, size, size * 1.6, (*colour, 1.0), (*colour, 0.0)))

    def sparks(self, at, t, n, speed, colour=(3.2, 1.9, 0.6), size=0.022, life=0.45):
        r = self.rnd
        for _ in range(n):
            v = self._dir(0.25) * speed * r.uniform(0.45, 1.15)
            self.parts.append(P(at, v, t, life * r.uniform(0.6, 1.3), size, size * 0.4, (*colour, 1.0), (1.6, 0.35, 0.05, 0.0),
                                gravity=-5.5, drag=2.0, tail=0.045))

    def smoke(self, at, t, n, size, colour=(0.16, 0.13, 0.11), alpha=0.6, rise=0.45, spread=0.45, life=0.9):
        r = self.rnd
        for _ in range(n):
            d = self._dir(0.1)
            p = np.array(at, float) + d * size * 0.5
            v = (d[0] * spread, d[1] * spread, abs(d[2]) * spread * 0.4 + rise)
            self.parts.append(P(p, v, t + r.uniform(0, 0.08), life * r.uniform(0.7, 1.25), size * r.uniform(0.6, 1.0),
                                size * r.uniform(1.9, 2.6), (*colour, alpha), (colour[0] * 1.6, colour[1] * 1.6, colour[2] * 1.6, 0.0),
                                kind=SMOKE, drag=2.4))

    def dust(self, at, t, n=7, size=0.11, spread=0.9):
        self.smoke((at[0], at[1], 0.06), t, n, size, (0.42, 0.33, 0.19), 0.55, 0.12, spread, 0.7)

    def dirt(self, at, t, n=18):
        r = self.rnd
        for _ in range(n):
            v = self._dir(0.55, 0.5) * r.uniform(0.9, 2.2)
            self.parts.append(P((at[0], at[1], 0.05), v, t + r.uniform(0, 0.12), r.uniform(0.35, 0.65), 0.045, 0.030,
                                (0.13, 0.08, 0.035, 1.0), (0.13, 0.08, 0.035, 0.6), kind=SMOKE, gravity=-6.0, drag=0.6))
        self.dust(at, t, 8, 0.13)

    def ring(self, at, t, radius, life=0.45, strength=1.0):
        self.rings.append((float(at[0]), float(at[1]), t, life, radius, strength))

    def shake(self, t, amount, dur=0.3):
        self.shakes.append((t, dur, amount))

    # ------------------------------------------------------------ whole events
    def muzzle(self, at, ahead, t, size=1.0):
        at, ahead = np.array(at, float), np.array(ahead, float)
        self.flash(at + ahead * 0.05 * size, t, 0.11 * size, (3.0, 1.9, 0.7), life=0.08)
        self.parts.append(P(at, ahead * 2.2, t, 0.08, 0.07 * size, 0.04 * size, (4.0, 2.6, 1.0, 1.0), tail=0.09))
        self.smoke(at + ahead * 0.10, t + 0.03, 4, 0.06 * size, (0.55, 0.50, 0.42), 0.40, 0.30, 0.25, 0.6)

    def hit(self, at, t, size=1.0):
        self.flash(at, t, 0.26 * size, life=0.12)
        self.sparks(at, t, int(14 * size), 2.2)
        self.smoke(at, t + 0.02, 5, 0.09 * size, (0.30, 0.25, 0.19), 0.55, 0.3, 0.5, 0.7)

    def blast(self, at, t, size=1.0):
        r = self.rnd
        at = np.array(at, float)
        self.flash(at + (0, 0, 0.18), t, 0.62 * size, (3.2, 2.0, 0.85), 0.16)
        for _ in range(int(16 * size)):
            d = self._dir(0.35)
            self.parts.append(P(at + d * 0.10 * size + (0, 0, 0.12), d * r.uniform(0.6, 1.5) * size, t + r.uniform(0, 0.05),
                                r.uniform(0.22, 0.42), 0.13 * size, 0.27 * size, (3.2, 1.5, 0.30, 0.85), (0.9, 0.12, 0.02, 0.0),
                                drag=4.0))
        self.smoke(at + (0, 0, 0.18), t + 0.09, int(11 * size), 0.17 * size, (0.075, 0.062, 0.055), 0.72, 0.60, 0.45, 1.25)
        self.sparks(at + (0, 0, 0.15), t, int(20 * size), 3.3, size=0.026, life=0.55)
        self.dust(at, t + 0.03, int(9 * size), 0.15 * size, 1.7)
        self.ring(at, t, 1.05 * size)
        self.shake(t, 4.5 * size)

    def tracer(self, a, b, t, dur, width=0.030, length=0.55, colour=(3.6, 2.4, 0.8), arc=0.0):
        self.bolts.append(Bolt(a, b, t, dur, width, length, (*colour, 1.0), arc))

    def beam(self, a, b, t, life, width, colour, arc=0.0):
        """A line that stays for a moment and thins away (the sniper's shot). With an arc it is drawn in short pieces."""
        path = Bolt(a, b, t, life, 0, 0, None, arc)
        n = 14 if arc else 1
        for i in range(n):
            self.beams.append((path.at(i / n), path.at((i + 1) / n), t, life, width, colour))

    def trail(self, a, b, t, dur, arc=0.0, n=22):
        """Smoke left behind along a rocket's path."""
        path = Bolt(a, b, t, dur, 0, 0, None, arc)
        for i in range(n):
            k = i / n
            self.parts.append(P(path.at(k), (self.rnd.uniform(-.1, .1), self.rnd.uniform(-.1, .1), 0.15), t + dur * k, 0.55,
                                0.045, 0.14, (0.50, 0.45, 0.38, 0.45), (0.6, 0.55, 0.48, 0.0), kind=SMOKE, drag=1.5))

    def move_dot(self, at, t, colour):
        self.parts.append(P((at[0], at[1], 0.07), (0, 0, 0), t, 1.0, 0.055, 0.03, (*colour, 0.9), (*colour, 0.0)))

    # ------------------------------------------------------------ each frame
    def shake_at(self, now):
        """How far the camera is knocked (logical pixels) just now."""
        x = y = 0.0
        self.shakes = [s for s in self.shakes if now < s[0] + s[1]]
        for t0, dur, amount in self.shakes:
            if now >= t0:
                a = amount * (1.0 - (now - t0) / dur) ** 2
                x, y = x + a * math.sin(now * 83.0), y + a * math.cos(now * 67.0)
        return x, y

    def rings_at(self, now):
        """Up to six (x, y, radius, strength) for the ground shader."""
        self.rings = [r for r in self.rings if now < r[2] + r[3]]
        out = []
        for x, y, t0, life, radius, strength in self.rings:
            if now >= t0:
                k = (now - t0) / life
                out.append((x, y, 0.15 + radius * (1.0 - (1.0 - k) ** 2), strength * (1.0 - k)))
        return out[-6:]

    def instances(self, now, eye):
        """(n, 12) floats: end a, end b, size, kind, rgba; the farthest first."""
        rows = []
        live = []
        for q in self.parts:
            age = now - q.t0
            if age >= q.life:
                continue
            live.append(q)
            if age < 0.0:
                continue
            k = age / q.life
            run = age if q.drag <= 0 else (1.0 - math.exp(-q.drag * age)) / q.drag
            at = q.p + q.v * run
            at[2] += 0.5 * q.gravity * age * age
            if at[2] < 0.02:
                at[2] = 0.02
            size = q.s0 + (q.s1 - q.s0) * k
            colour = [a + (b - a) * k for a, b in zip(q.c0, q.c1)]
            back = at
            if q.tail:
                vel = q.v * math.exp(-q.drag * age)
                vel[2] += q.gravity * age
                back = at - vel * q.tail
            rows.append((*back, *at, size, q.kind, *colour))
        self.parts = live
        self.bolts = [b for b in self.bolts if now < b.t0 + b.dur]
        for b in self.bolts:
            k = (now - b.t0) / b.dur
            if k < 0.0:
                continue
            head = b.at(k)
            tail = b.at(max(0.0, k - b.length / max(0.1, float(np.linalg.norm(b.b - b.a)))))
            rows.append((*tail, *head, b.width, GLOW, *b.colour))
            rows.append((*head, *head, b.width * 3.2, GLOW, b.colour[0] * 0.5, b.colour[1] * 0.4, b.colour[2] * 0.3, 0.8))
        self.beams = [b for b in self.beams if now < b[2] + b[3]]
        for a, b, t0, life, width, colour in self.beams:
            k = (now - t0) / life
            if k >= 0.0:
                rows.append((*a, *b, width * (1.0 - 0.6 * k), GLOW, *colour, (1.0 - k) ** 1.5))
        if not rows:
            return np.zeros((0, 12), "f4")
        arr = np.array(rows[-MAX_ITEMS:], "f4")
        mid = (arr[:, 0:3] + arr[:, 3:6]) * 0.5
        return arr[np.argsort(-((mid - np.asarray(eye, "f4")) ** 2).sum(axis=1))]
