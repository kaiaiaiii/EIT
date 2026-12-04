#!/usr/bin/env python3
"""
experiment.py - measured data of the 3D-EIT test rig (06_AutomaticMeasurement) -> network / classical input.

Rig: pipe d = 124 mm, rings 16 (+62 mm) / 32 (0) / 16 (-62 mm), same numbering as core/config.py,
pattern 64N with frequency multiplexing (channel k = adjacent pair inside its ring), double electrodes,
3 non-conducting PLA spheres d = 25 mm on strings, placed by a UR3 robot.

Files per measurement folder (LabVIEW):
    Info.csv              row 1 frequencies, 3/4 source/sink per channel, rows 5-7 sphere x, y, h [mm] (plate coords,
                          (180|180) above the pipe axis, h = height change relative to the start of the series)
    Measurement_FT.csv    complex 64 x 64 per frame, row = electrode, column = channel
    Reference_FT.csv      reference frame(s), same format

Findings on Dataset1 (28.10., 141 frames, 12:14-14:21):
    - the DFT phase of every frequency channel changes from frame to frame (frame start not synchronised to the
      generator) -> per channel phase alignment
    - electrode contacts toggle during the series (drive voltage |V[k,src]-V[k,snk]| halves or drops to ~0 for
      some channels; state changes at frames 3, 12, 47) -> per segment electrode masks
    - the single reference (12:12, spheres somewhere in the pipe) differs from the later frames by 3-17 % of |V0|,
      a 25 mm sphere changes the data by ~1 % -> drift dominates. Usable: reference = mean over the frames of a
      segment with constant electrode state, linear drift per entry removed (sphere positions are random in time).
      The network expects V(spheres) - V(water): the mean field of the phantom distribution, simulated (m_sim, no
      labels of the series needed), is added back.

Processing (prepare_series):
    1. transpose to V[channel k, electrode m] (= simulation convention)
    2. split the series into segments of constant electrode state (drive voltages), drop segments < min_len frames
    3. per segment: electrodes usable in all its frames (not dead, drive unchanged), reference Rs = mean frame,
       phase alignment of every frame onto Rs
    4. calibration to the simulation: per channel complex gain g_k = <V0_sim, Rs> / <V0_sim, V0_sim> on the used
       electrodes, dv = Re((M - Rs) / g_k)  -> volts of the simulated sensor (1 mA, sigma_water of the model)
    5. re-referencing: per channel subtract the mean over the used electrodes (the rig measures against a ground rod,
       the simulation against the mean of all electrodes; this makes both identical, see reref())
    6. remove mean and linear trend in time per data entry (within the segment)

    python experiment.py --src .../Dataset1 --out data/exp/dataset1.npz
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np

from common import build_sensor

HERE = Path(__file__).resolve().parent
RING = np.r_[np.zeros(32), np.ones(16), 2 * np.ones(16)].astype(int)
PAIRS = np.array([(k, (k + 1) % 32) for k in range(32)] + [(32 + k, 32 + (k + 1) % 16) for k in range(16)]
                 + [(48 + k, 48 + (k + 1) % 16) for k in range(16)])
_NUM = re.compile(r"([+-]?[\d.]+)\s*([+-][\d.]+)\s*i")


# ----------------------------------------------------------------------------- reading
def parse_ft(path):
    frames, cur, stamps = [], [], []
    for line in open(path, encoding="latin1").read().split("\n"):
        cells = [c for c in line.split("\t") if c.strip()]
        if len(cells) == 64:
            cur.append([complex(*map(float, _NUM.match(c.replace(",", ".")).groups())) for c in cells])
        else:
            if cur:
                frames.append(cur)
                cur = []
            if cells and ":" in cells[0]:
                stamps.append(cells[0].strip())
    if cur:
        frames.append(cur)
    return np.array(frames), stamps


def read_info(path):
    rows = open(path, encoding="latin1").read().split("\n")
    num = lambda r: [float(x.replace(",", ".")) for x in r.split("\t") if x.strip()]  # noqa: E731
    src, snk = np.array(num(rows[2]), int), np.array(num(rows[3]), int)
    spheres = np.array([num(rows[i])[:3] for i in (4, 5, 6)])
    return src, snk, spheres, "\n".join(r.strip() for r in rows[8:] if r.strip())


def load_series(src):
    """All 'Automatic<n>' folders of a series, sorted by n."""
    src = Path(src)
    dirs = sorted([d for d in src.iterdir() if d.name.startswith("Automatic")], key=lambda d: int(d.name[9:]))
    M, R, S, names, stamps = [], [], [], [], []
    comment = ""
    for d in dirs:
        s, t, sph, comment = read_info(d / "Info.csv")
        if not (np.array_equal(s, PAIRS[:, 0]) and np.array_equal(t, PAIRS[:, 1])):
            raise ValueError(f"{d.name}: excitation pairs differ from 64N")
        m, st = parse_ft(d / "Measurement_FT.csv")
        r, _ = parse_ft(d / "Reference_FT.csv")
        M.append(m[0].T)
        R.append(r.mean(0).T)
        S.append(sph)
        names.append(d.name)
        stamps.append(st[0] if st else "")
    R = np.array(R)
    if np.abs(R - R[0]).max() > 0:
        print("warning: reference differs between folders - using the first one")
    return dict(M=np.array(M), R=R[0], spheres=np.array(S), names=np.array(names), stamps=np.array(stamps),
                comment=comment)


# ----------------------------------------------------------------------------- quality
def drive(V):
    """|V[k, src_k] - V[k, snk_k]| per channel."""
    k = np.arange(64)
    return np.abs(V[k, PAIRS[:, 0]] - V[k, PAIRS[:, 1]])


def nominal_drive(frames):
    """Nominal drive voltage per ring: 90th percentile over channels and frames."""
    d = np.array([drive(F) for F in frames])
    return np.array([np.percentile(d[:, RING == r], 90) for r in range(3)])


def electrode_ok(F, R, nominal, dead=0.6, change=0.2):
    """Electrodes usable for the difference F - R."""
    dF, dR = drive(F), drive(R)
    nom = nominal[RING]
    ok = np.ones(64, bool)
    for e in range(64):
        ch = np.where((PAIRS == e).any(1))[0]             # the two channels using electrode e
        if (dF[ch] < dead * nom[ch]).all() or (dR[ch] < dead * nom[ch]).all():
            ok[e] = False
        if (np.abs(np.log(dF[ch] / np.maximum(dR[ch], 1e-12))) > np.log(1 + change)).all():
            ok[e] = False
    # a channel whose drive is ~0 makes both of its electrodes unusable
    for k in np.where((dF < 0.25 * nom) | (dR < 0.25 * nom))[0]:
        ok[PAIRS[k]] = False
    return ok


def used_mask(base_mask, ok):
    """(nE, nM) entries: channel with two good electrodes, measured on a good electrode."""
    return base_mask & ok[None, :] & ok[PAIRS].all(1)[:, None]


def reref(V, used):
    """Per channel: subtract the mean over the used electrodes; unused entries = 0. Works on (..., nE, nM)."""
    V = np.where(used, V, 0)
    n = np.maximum(used.sum(-1, keepdims=True), 1)
    return np.where(used, V - V.sum(-1, keepdims=True) / n, 0)


def align(F, R):
    """Rotate every channel (row) of F onto the phase of the reference channel."""
    c = (np.conj(R) * F).sum(1)
    return F * (np.conj(c) / np.abs(c))[:, None]


def channel_gain(R, V0, used):
    """Complex gain per channel, measured reference ~ g_k * simulated reference (both re-referenced)."""
    Rr, Vr = reref(R, used), reref(V0, used)
    return (Vr * Rr).sum(1) / np.maximum((Vr ** 2).sum(1), 1e-30)


# ----------------------------------------------------------------------------- full pipeline
def prepare(series, V0_full, base_mask):
    """-> dict(dv (n, 64, 64) float32 in simulated volts, re-referenced; used (n, 64, 64) bool; ok (n, 64) bool;
              model_err (n,), gain (n, 64) complex)"""
    M, R = series["M"], series["R"]
    nominal = nominal_drive(np.concatenate([M, R[None]]))
    out = dict(dv=[], used=[], ok=[], model_err=[], noise_imag=[])
    for F in M:
        Fa = align(F, R)
        ok = electrode_ok(Fa, R, nominal)
        used = used_mask(base_mask, ok)
        g = channel_gain(R, V0_full, used)
        gs = np.where(np.abs(g) > 0, g, 1)
        D = reref(Fa - R, used) / gs[:, None]
        res = reref(R, used) - g[:, None] * reref(V0_full, used)
        out["dv"].append(np.where(used, D.real, 0).astype(np.float32))
        out["noise_imag"].append(np.linalg.norm(D.imag[used]) / max(np.linalg.norm(D.real[used]), 1e-30))
        out["used"].append(used)
        out["ok"].append(ok)
        out["model_err"].append(np.linalg.norm(res[used]) / np.linalg.norm(reref(R, used)[used]))
    return {k: np.array(v) for k, v in out.items()} | dict(nominal=nominal)


def segments(M, tol=0.2, min_len=10, flaky_n=3):
    """Runs of constant electrode state, judged by the drive voltages of the channels.
    - electrodes of channels whose drive jumps (> tol x nominal) at least flaky_n times are 'flaky' -> excluded for
      the whole series and ignored here
    - a frame deviating from the running segment while the next frame matches it again is dropped (outlier)
    - otherwise a deviation starts a new segment; segments shorter than min_len are dropped
    Returns (list of index arrays, flaky electrodes bool (64,), dropped outlier frames)."""
    d = np.array([drive(F) for F in M])
    nom = nominal_drive(M)[RING]
    jumps = (np.abs(d[1:] - d[:-1]) > tol * nom).sum(0)
    flaky = np.zeros(64, bool)
    for k in np.where(jumps >= flaky_n)[0]:
        a, b = PAIRS[k]
        nb = [c for c in np.where((PAIRS == a).any(1) | (PAIRS == b).any(1))[0] if c != k and jumps[c] >= flaky_n]
        shared = [e for e in (a, b) if any(e in PAIRS[c] for c in nb)]
        flaky[shared if shared else [a, b]] = True
    watch = ~flaky[PAIRS].any(1)                              # channels not touching a flaky electrode
    differs = lambda i, ref: (np.abs(d[i] - ref) > tol * nom)[watch].any()   # noqa: E731
    segs, cur, out = [], [0], []
    for i in range(1, len(M)):
        ref = np.median(d[cur], 0)
        if not differs(i, ref):
            cur.append(i)
        elif i + 1 < len(M) and not differs(i + 1, ref):
            out.append(i)
        else:
            segs.append(np.array(cur))
            cur = [i]
    segs.append(np.array(cur))
    return [s for s in segs if len(s) >= min_len], flaky, out


def prepare_series(series, V0_full, base_mask, min_len=10, detrend=True):
    """Series-referenced difference data, see module doc.
    -> dict(dv (n, 64, 64) float32 simulated volts (0 outside used), used (n, 64, 64), ok (n, 64), frame (n,)
            index into the series, segment (n,), model_err per segment)"""
    M = series["M"]
    nominal = nominal_drive(M)
    out = dict(dv=[], used=[], ok=[], frame=[], segment=[], model_err=[], imag_ratio=[])
    segs, flaky, _ = segments(M, min_len=min_len)
    for si, ix in enumerate(segs):
        Rs = M[ix].mean(0)
        for _ in range(3):                                   # mean of the phase-aligned frames
            Rs = np.mean([align(M[i], Rs) for i in ix], 0)
        ok = np.all([electrode_ok(align(M[i], Rs), Rs, nominal) for i in ix], 0) & ~flaky
        used = used_mask(base_mask, ok)
        g = channel_gain(Rs, V0_full, used)
        g = np.where(np.abs(g) > 0, g, 1)
        D = np.array([reref(align(M[i], Rs) - Rs, used) / g[:, None] for i in ix])
        Dr = D.real[:, used]
        if detrend:
            t = np.arange(len(ix), dtype=float)
            A = np.c_[np.ones_like(t), t - t.mean()]
            Dr = Dr - A @ np.linalg.lstsq(A, Dr, rcond=None)[0]
        dv = np.zeros((len(ix),) + used.shape, np.float32)
        dv[:, used] = Dr
        out["dv"] += list(dv)
        out["used"] += [used] * len(ix)
        out["ok"] += [ok] * len(ix)
        out["frame"] += list(ix)
        out["segment"] += [si] * len(ix)
        res = reref(Rs, used) - g[:, None] * reref(V0_full, used)
        out["model_err"].append(np.linalg.norm(res[used]) / np.linalg.norm(reref(Rs, used)[used]))
        out["imag_ratio"].append(np.linalg.norm(D.imag[:, used]) / np.linalg.norm(D.real[:, used]))
    return {k: np.array(v) for k, v in out.items()} | dict(flaky=flaky)


def sphere_centres(spheres, theta_deg, z0, sign=1.0, mirror=False, dz=(0.0, 0.0, 10.0), centre=(180.0, 180.0)):
    """Plate coordinates (x, y, h) [mm] -> sensor coordinates [m] (x, y, z), see calibrate in exp_eval.py.
    theta: rotation plate -> sensor, z = sign * h + z0 + dz_i (dz: S3 hangs 10 mm higher, Info comment)."""
    x, y, h = spheres[..., 0] - centre[0], spheres[..., 1] - centre[1], spheres[..., 2]
    if mirror:
        y = -y
    t = np.radians(theta_deg)
    xs, ys = np.cos(t) * x - np.sin(t) * y, np.sin(t) * x + np.cos(t) * y
    zs = sign * h + z0 + np.asarray(dz)
    return np.stack([xs, ys, zs], -1) * 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/nishome/kai/Documents/02_EIT/nico/exp/06_AutomaticMeasurement/Dataset1")
    ap.add_argument("--out", default=str(HERE / "data" / "exp" / "dataset1.npz"))
    a = ap.parse_args()
    from classical import Classical
    from common import to_matrix
    cfg, el, prot = build_sensor()
    C = Classical(need_model=False)
    V0 = to_matrix(C.V0, prot.mask)
    s = load_series(a.src)
    p = prepare_series(s, V0, prot.mask)
    fixed = prepare(s, V0, prot.mask)                       # single-reference variant, only for the report
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **p, spheres=s["spheres"], names=s["names"], stamps=s["stamps"],
                        comment=s["comment"], M=s["M"], R=s["R"], dv_fixed=fixed["dv"], used_fixed=fixed["used"])
    for si in np.unique(p["segment"]):
        f = p["frame"][p["segment"] == si]
        print(f"segment {si}: frames {f[0]}-{f[-1]} ({len(f)}), good electrodes {p['ok'][p['segment'] == si][0].sum()}, "
              f"data {p['used'][p['segment'] == si][0].sum()} of {prot.mask.sum()}, model error ref vs sim "
              f"{p['model_err'][si]:.3f}, imag/real of the difference {p['imag_ratio'][si]:.2f}")
    print(f"flaky electrodes (excluded for the whole series): {np.where(p['flaky'])[0].tolist()}")
    print(f"frames not used: {sorted(set(range(len(s['M']))) - set(p['frame'].tolist()))}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    main()
