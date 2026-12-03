"""
patterns.py - excitation (current injection) and measurement protocols, including 3D patterns.

A protocol is defined by
    I     (L, nE)   electrode current of every excitation channel k (columns sum to zero)
    M     (L, nM)   measurement functionals, V[k, m] = M[:, m]^T U_k   (columns sum to zero)
    mask  (nE, nM)  True = measurement m is used in channel k
Every channel injects the same total current: sum of the positive entries of I[:, k] = amp.
For a pair channel (A, B) this means +amp into A and -amp out of B.

Pattern string = one or more parts joined with '+'; the channels are concatenated in that order.

  In-plane (2D) pair patterns - both electrodes on the same ring (only rings with drive=True):
    64N                  adjacent pairs in every ring (hardware pattern, 64 channels)
    64NC                 middle ring distance 2 (same angles as outer rings), outer rings adjacent
    adjacent | opposite | dist<k> | skip<k>     same rule for every drive ring (dist1 = adjacent)
    mid=dist2,top=dist1,bottom=dist1             ring-specific rules

  Cross-ring (3D) pair patterns - source and sink on DIFFERENT rings, the current has to flow
  axially through the volume between the rings:
    <A>-<B>@<deg>        every electrode a of ring A against the electrode of ring B closest to the
                         angle phi_a + deg.  e.g.  top-mid@0, top-bottom@180, bottom-mid@90
    axial                top-mid@0 + bottom-mid@0           (32 ch.; vertical, close to the wall)
    skew<deg>            top-mid@deg + bottom-mid@deg       (32 ch.; inclined / helical)
    through[<deg>]       top-bottom@deg, default 180        (16 ch.; diagonal through the axis,
                                                             across the whole region of interest)
    64N3D                64N + axial + through             (112 ch.; recommended 3D preset)
    64NC3D               64NC + axial + through            (112 ch.)

  Multi-electrode (3D) patterns - several electrodes inject at the same time:
    trig<K>[:<A>-<B>]    trigonometric ring-against-ring patterns, default rings top-bottom:
                         ring A carries +f(phi), ring B carries -f(phi) with
                         f = 1 (k = 0, uniform ring-to-ring current),  cos(k phi), sin(k phi)  k = 1..K
                         -> 2K + 1 channels. The field runs axially and is angularly modulated
                         (3D analogue of the optimal trigonometric patterns, Isaacson 1986).
                         Needs a current source per electrode (not a 2-terminal multiplexer!).

  File:
    path/to/file.csv     two integer columns A,B (0-based electrode numbers) = pair channels, or
                         L columns = one current vector per row (scaled to total current amp)

Measurement pattern:
    single    single-ended potential of every electrode against the mean of all electrodes
              (like the 64 x 64 hardware matrix)
    adjacent  differential voltage between neighbouring electrodes of each ring
Measurements touching a current-carrying electrode are discarded (their value is dominated by the
contact impedance), see Protocol.mask.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .electrodes import Electrodes

PRESETS = {
    "64N3D": "64N+axial+through",
    "64NC3D": "64NC+axial+through",
}
_CROSS = re.compile(r"^([a-z]+)-([a-z]+)(?:@([+-]?\d+(?:\.\d+)?))?$")
_TRIG = re.compile(r"^trig(\d+)(?::([a-z]+)-([a-z]+))?$")


# ----------------------------------------------------------------------------- pair rules
def _ring_rule(el, q, rule):
    """Pairs (A, B) inside ring q with a fixed index distance."""
    idx = el.ring_indices(q)
    n = len(idx)
    rule = rule.strip().lower()
    if rule in ("adjacent", "n"):
        d = 1
    elif rule == "opposite":
        d = n // 2
    elif rule.startswith("dist"):
        d = int(rule[4:])
    elif rule.startswith("skip"):                 # skip k electrodes in between = distance k+1
        d = int(rule[4:]) + 1
    else:
        raise ValueError(f"unknown ring rule '{rule}'")
    if not 0 < d < n:
        raise ValueError(f"distance {d} invalid for ring with {n} electrodes")
    return np.column_stack([idx, idx[(np.arange(n) + d) % n]])


def _nearest(el, ring, angle):
    """Electrode of `ring` whose centre angle is closest to `angle`."""
    idx = el.ring_indices(ring)
    d = np.abs(np.angle(np.exp(1j * (el.angle[idx] - angle))))
    return int(idx[np.argmin(d)])


def cross_ring_pairs(el, ring_a, ring_b, offset_deg=0.0):
    """Each electrode a of ring_a (source) against the electrode of ring_b (sink) nearest to
    angle(a) + offset. The current path leaves the electrode plane -> 3D pattern."""
    if ring_a == ring_b:
        raise ValueError("cross-ring pattern needs two different rings, use dist<k> for in-ring pairs")
    off = np.radians(offset_deg)
    return np.array([(a, _nearest(el, ring_b, el.angle[a] + off)) for a in el.ring_indices(ring_a)])


def _axial(el):
    """Outer rings against the middle ring at the same angle (kept for backward compatibility)."""
    return np.vstack([cross_ring_pairs(el, "top", "mid", 0.0), cross_ring_pairs(el, "bottom", "mid", 0.0)])


def _pairs_to_currents(pairs, L, amp):
    I = np.zeros((L, len(pairs)))
    I[pairs[:, 0], np.arange(len(pairs))] = amp
    I[pairs[:, 1], np.arange(len(pairs))] = -amp
    return I


# ----------------------------------------------------------------------------- multi-electrode
def trig_currents(el, K, ring_a="top", ring_b="bottom", amp=1.0):
    """Trigonometric ring-against-ring patterns (2K+1 channels), see module doc."""
    ia, ib = el.ring_indices(ring_a), el.ring_indices(ring_b)
    if K > min(len(ia), len(ib)) // 2:
        raise ValueError(f"trig{K}: K must be <= {min(len(ia), len(ib)) // 2} (higher modes alias)")
    cols, names = [], []
    for k in range(K + 1):
        for kind in (("one",) if k == 0 else ("cos", "sin")):
            I = np.zeros(el.n)
            for idx, sgn in ((ia, 1.0), (ib, -1.0)):
                phi = el.angle[idx]
                if kind == "one":                          # uniform: whole ring A -> whole ring B
                    I[idx] += sgn / len(idx)
                else:                                      # cos/sin(k phi) sums to 0 on each ring
                    I[idx] += sgn * (np.cos(k * phi) if kind == "cos" else np.sin(k * phi))
            I[np.abs(I) < 1e-12] = 0.0
            if not np.any(I):
                continue                                   # e.g. sin(8 phi) vanishes on 16 electrodes
            cols.append(I)
            names.append(f"trig {ring_a}-{ring_b} k={k} {kind}")
    return _normalise(np.column_stack(cols), amp), names


def _normalise(I, amp):
    """Scale every column to total injected current amp (sum of positive entries)."""
    pos = np.clip(I, 0, None).sum(axis=0)
    if np.any(pos <= 0):
        raise ValueError("current pattern without injection")
    return I * (amp / pos)


# ----------------------------------------------------------------------------- pattern parser
@dataclass
class Excitation:
    I: np.ndarray                    # (L, nE) electrode currents [A]
    pairs: np.ndarray                # (nE, 2) source/sink electrode, (-1, -1) for multi-electrode channels
    groups: list = field(default_factory=list)   # [(label, start, stop)] channel families in order

    @property
    def n(self):
        return self.I.shape[1]

    @property
    def is_pairwise(self):
        return bool(np.all(self.pairs >= 0))


def _drive_check(el, rings, part):
    drive = {r.name for r in el.rings if r.drive}
    bad = [q for q in rings if q not in drive]
    if bad:
        raise ValueError(f"pattern '{part}' needs ring(s) {bad} to drive current (see --drive-rings)")


def excitation(el: Electrodes, spec: str, amp=1.0) -> Excitation:
    """Parse a pattern string (see module doc) into current vectors."""
    names = [r.name for r in el.rings]
    drive = [r.name for r in el.rings if r.drive]
    spec = PRESETS.get(spec.strip().upper(), spec)
    parts = []
    for p in spec.split("+"):                       # expand presets used inside combinations
        p = p.strip()
        parts += PRESETS[p.upper()].split("+") if p.upper() in PRESETS else [p]

    Is, pairs, groups, n0 = [], [], [], 0

    def add(I, P, label):
        nonlocal n0
        Is.append(I); pairs.append(P); groups.append((label, n0, n0 + I.shape[1])); n0 += I.shape[1]

    def add_pairs(P, label):
        P = np.asarray(P, dtype=int).reshape(-1, 2)
        add(_pairs_to_currents(P, el.n, amp), P, label)

    for part in parts:
        part = part.strip()
        low, key = part.lower(), part.upper()
        if key in ("64N", "64NC"):
            rules = {q: ("dist2" if (key == "64NC" and q == "mid") else "dist1") for q in names}
            for q in names:
                if q in drive:
                    add_pairs(_ring_rule(el, q, rules[q]), f"{key} {q}")
        elif low == "axial":
            _drive_check(el, ["top", "bottom", "mid"], part)
            add_pairs(_axial(el), "axial top/bottom-mid @0")
        elif low.startswith("skew"):
            deg = float(low[4:])
            _drive_check(el, ["top", "bottom", "mid"], part)
            add_pairs(np.vstack([cross_ring_pairs(el, "top", "mid", deg), cross_ring_pairs(el, "bottom", "mid", deg)]),
                      f"skew top/bottom-mid @{deg:g}")
        elif low.startswith("through"):
            deg = float(low[7:]) if len(low) > 7 else 180.0
            _drive_check(el, ["top", "bottom"], part)
            add_pairs(cross_ring_pairs(el, "top", "bottom", deg), f"through top-bottom @{deg:g}")
        elif _TRIG.match(low):
            m = _TRIG.match(low)
            a, b = (m.group(2) or "top"), (m.group(3) or "bottom")
            _drive_check(el, [a, b], part)
            I, _ = trig_currents(el, int(m.group(1)), a, b, amp)
            add(I, np.full((I.shape[1], 2), -1), f"trig{m.group(1)} {a}-{b}")
        elif _CROSS.match(low) and _CROSS.match(low).group(1) in names and _CROSS.match(low).group(2) in names:
            m = _CROSS.match(low)
            _drive_check(el, [m.group(1), m.group(2)], part)
            deg = float(m.group(3) or 0.0)
            add_pairs(cross_ring_pairs(el, m.group(1), m.group(2), deg), f"{m.group(1)}-{m.group(2)} @{deg:g}")
        elif low.endswith(".csv") or Path(part).is_file():
            A = np.loadtxt(part, delimiter=",", ndmin=2)
            if A.shape[1] == el.n:
                I = _normalise(A.T.astype(float), amp)
                add(I, np.full((I.shape[1], 2), -1), Path(part).name)
            else:
                add_pairs(A[:, :2].astype(int), Path(part).name)
        else:
            rules = dict(kv.split("=") for kv in part.split(",")) if "=" in part else {q: part for q in names}
            for q in names:
                if q in rules and q in drive:
                    add_pairs(_ring_rule(el, q, rules[q]), f"{rules[q]} {q}")
    if not Is:
        raise ValueError(f"pattern '{spec}' produced no channels (drive rings: {drive})")
    I, P = np.hstack(Is), np.vstack(pairs)
    pw = P[:, 0] >= 0
    if np.any(P[pw] >= el.n) or np.any(P[pw, 0] == P[pw, 1]):
        raise ValueError("invalid excitation pairs")
    if np.any(np.abs(I.sum(axis=0)) > 1e-9 * amp):
        raise ValueError("excitation currents do not sum to zero")
    return Excitation(I, P, groups)


def excitation_pattern(el: Electrodes, spec: str) -> np.ndarray:
    """Pair-only interface (old API): excitation pairs, shape (n_channels, 2)."""
    ex = excitation(el, spec)
    if not ex.is_pairwise:
        raise ValueError(f"pattern '{spec}' contains multi-electrode channels - use excitation()")
    return ex.pairs


def measurement_matrix(el: Electrodes, spec: str):
    """Return (M, touched): M (L, n_meas) with V_meas = M^T U, touched[m] = electrodes involved in m."""
    L = el.n
    spec = spec.lower()
    if spec == "single":
        M = np.eye(L) - 1.0 / L
        touched = [np.array([e]) for e in range(L)]
    elif spec == "adjacent":
        pairs = np.vstack([_ring_rule(el, q, "dist1") for q in range(len(el.rings))])
        M = np.zeros((L, len(pairs)))
        M[pairs[:, 0], np.arange(len(pairs))] = 1.0
        M[pairs[:, 1], np.arange(len(pairs))] = -1.0
        touched = list(pairs)
    else:
        raise ValueError(f"unknown measurement pattern '{spec}'")
    return M, touched


@dataclass
class Protocol:
    exc: np.ndarray          # (nE, 2) excitation pairs; (-1, -1) for multi-electrode channels
    I: np.ndarray            # (L, nE) electrode currents per channel [A]
    M: np.ndarray            # (L, nM) measurement functionals (columns sum to 0)
    mask: np.ndarray         # (nE, nM) bool, True = measurement is used
    amp: float
    pattern: str
    measurement: str
    groups: list = field(default_factory=list)   # [(label, start, stop)] channel families

    @classmethod
    def build(cls, el: Electrodes, pattern="64N", measurement="single", amp=1e-3):
        ex = excitation(el, pattern, amp)
        M, touched = measurement_matrix(el, measurement)
        active = np.abs(ex.I) > 1e-9 * amp                     # (L, nE) current-carrying electrodes
        mask = np.array([[not active[t, k].any() for t in touched] for k in range(ex.n)])
        return cls(ex.pairs, ex.I, M, mask, amp, pattern, measurement, ex.groups)

    @property
    def n_exc(self):
        return self.I.shape[1]

    @property
    def n_data(self):
        return int(self.mask.sum())

    def full_matrix(self, U):
        """V[k, m] for all channels k and measurements m (U: electrode potentials (L, nE))."""
        return (self.M.T @ U).T

    def extract(self, U):
        """Measurement vector of the used (masked) entries."""
        return self.full_matrix(U)[self.mask]

    def describe(self):
        lines = [f"  {lab:<34s} channels {a:3d}-{b-1:3d}  ({b-a:3d} ch., {int(self.mask[a:b].sum()):5d} data)"
                 for lab, a, b in self.groups]
        return "\n".join(lines)
