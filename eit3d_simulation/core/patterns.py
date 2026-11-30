"""
patterns.py - excitation (current injection) and measurement protocols.

Excitation pattern = list of channels k, each a pair (A_k, B_k): +I into A_k, -I out of B_k.
Accepted pattern strings (combine several with '+'):
    64N                  adjacent pairs in every ring (hardware pattern, 64 channels)
    64NC                 middle ring distance 2 (same angles as outer rings), outer rings adjacent
    adjacent | opposite | dist<k>      same rule for every drive ring (dist1 = adjacent)
    mid=dist2,top=dist1,bottom=dist1   ring-specific rules
    axial                each electrode of an outer ring against the middle-ring electrode at the same angle
    path/to/file.csv     two integer columns A,B (0-based electrode numbers)
Only rings with drive=True (SensorConfig.drive_rings) inject current for the ring-wise rules.

Measurement pattern:
    single    single-ended potential of every electrode against the mean of all electrodes
              (like the 64 x 64 hardware matrix)
    adjacent  differential voltage between neighbouring electrodes of each ring
Measurements touching a current-carrying electrode are discarded (their value is dominated by
the contact impedance), see Protocol.mask.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .electrodes import Electrodes


def _ring_rule(el, q, rule):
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


def _axial(el):
    mid = el.ring_indices("mid")
    pairs = []
    for name in ("top", "bottom"):
        for e in el.ring_indices(name):
            dphi = np.abs(np.angle(np.exp(1j * (el.angle[mid] - el.angle[e]))))
            pairs.append((e, mid[np.argmin(dphi)]))
    return np.array(pairs)


def excitation_pattern(el: Electrodes, spec: str) -> np.ndarray:
    """Return the excitation pairs, shape (n_channels, 2)."""
    names = [r.name for r in el.rings]
    drive = [r.name for r in el.rings if r.drive]
    out = []
    for part in spec.split("+"):
        part = part.strip()
        key = part.upper()
        if key == "64N":
            rules = {q: "dist1" for q in names}
        elif key == "64NC":
            rules = {q: ("dist2" if q == "mid" else "dist1") for q in names}
        elif part.lower() == "axial":
            out.append(_axial(el)); continue
        elif part.lower().endswith(".csv") or Path(part).is_file():
            out.append(np.loadtxt(part, delimiter=",", dtype=int, ndmin=2)[:, :2]); continue
        elif "=" in part:
            rules = dict(kv.split("=") for kv in part.split(","))
        else:
            rules = {q: part for q in names}
        for q in names:
            if q in rules and q in drive:
                out.append(_ring_rule(el, q, rules[q]))
    pairs = np.vstack(out).astype(int)
    if pairs.min() < 0 or pairs.max() >= el.n or np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("invalid excitation pairs")
    return pairs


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
    exc: np.ndarray          # (nE, 2) excitation pairs
    I: np.ndarray            # (L, nE) electrode currents per channel [A]
    M: np.ndarray            # (L, nM) measurement functionals (columns sum to 0)
    mask: np.ndarray         # (nE, nM) bool, True = measurement is used
    amp: float
    pattern: str
    measurement: str

    @classmethod
    def build(cls, el: Electrodes, pattern="64N", measurement="single", amp=1e-3):
        exc = excitation_pattern(el, pattern)
        I = np.zeros((el.n, len(exc)))
        I[exc[:, 0], np.arange(len(exc))] = amp
        I[exc[:, 1], np.arange(len(exc))] = -amp
        M, touched = measurement_matrix(el, measurement)
        mask = np.array([[len(set(t) & set(p)) == 0 for t in touched] for p in exc])
        return cls(exc, I, M, mask, amp, pattern, measurement)

    @property
    def n_data(self):
        return int(self.mask.sum())

    def full_matrix(self, U):
        """V[k, m] for all channels k and measurements m (U: electrode potentials (L, nE))."""
        return (self.M.T @ U).T

    def extract(self, U):
        """Measurement vector of the used (masked) entries."""
        return self.full_matrix(U)[self.mask]
