#!/usr/bin/env python3
"""
EIT-Benchmark für Zweiphasenströmung im Rohr (16 Elektroden, 2D)

Vergleicht unter identischen Bedingungen:
  gn_tik    Gauss-Newton One-Step (linearisiert, Differenzdaten) mit Tikhonov
  gn_iter   Gauss-Newton iterativ (nichtlinear, ln σ) mit Tikhonov
  unet      U-Net-Nachverarbeitung des gn_tik-Bildes (residual)
  fno       Fourier Neural Operator auf dem gn_tik-Bild (residual)
  tss_orig  TSS-ConvNet wie im Paper (Rohmessungen 16x13, Normierung pro Sample)
  tss_plus  TSS-ConvNet verbessert (komplexer Spektralpfad, relatives 16x16-Raster)

Ablauf
  1. Daten: eigenes FEM mit Complete Electrode Model (CEM) auf feinem Netz,
     Phantome: Kreise (wie Paper), Blasen, Schichtung, Ringströmung, Pfropfen.
     Alternativ eigene Daten (z.B. EIDORS) per --data laden.
  2. Klassik: Jacobi-Matrix auf GRÖBEREM Netz (kein inverse crime),
     λ per Validierung gewählt.
  3. Lernverfahren: gleiche Daten, gleiche Loss (maskierte MSE auf
     normiertem ln σ), gleiches Rauschen (zufälliges SNR im Training).
  4. Test bei mehreren SNR mit identischem Rauschen für alle Verfahren.
     Metriken: MSE, RE, CC (wie Paper), Gas-IoU, Void-Anteil-Fehler, Zeit.

Aufruf
  python eit_benchmark.py --quick                      # Schnelltest
  python eit_benchmark.py --classic-only               # ohne PyTorch
  python eit_benchmark.py --n-samples 20000 --epochs 60 --device cuda
  python eit_benchmark.py --methods gn_tik,unet,tss_plus

Eigene Daten (--data datei.npz): Schlüssel
  du   (N,208)  Differenzspannungen, Reihenfolge wie measurement_pairs()
  vref (208,)   Referenzspannungen (homogen)
  img  (N,64,64) ln σ auf dem Pixelraster [-1,1]^2 (σ_Wasser = 1)
  kind (N,)     optional, Index in KINDS
  Hinweis: Für gn_* muss die Geometrie (Elektrodenlage/-breite, Kontakt-
  impedanz, Skalierung) zum internen Modell passen, sonst Jacobi anpassen.

Abhängigkeiten: numpy, scipy, matplotlib; für Lernverfahren torch >= 2.0
und tss_convnet.py im selben Ordner.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import Delaunay, cKDTree

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH = True
except ImportError:
    TORCH = False

N_EL = 16
SIGMA_GAS = 1e-4
LOG_GAS = math.log(SIGMA_GAS)
GAS_THR_TRUE = 0.5 * LOG_GAS          # Pixel mit ln σ < dieser Schwelle = Gas
KINDS = ["circles", "bubbly", "stratified", "annular", "slug"]
CLASSIC = {"gn_tik", "gn_iter"}
LEARNED = ["tss_orig", "tss_plus", "fno", "unet"]


# ==========================================================================
# Messmuster (gleiche Reihenfolge wie tss_convnet.measurement_index_table)
# ==========================================================================
def measurement_pairs(n_el=N_EL):
    """Benachbarte Anregung (k,k+1), differentielle Messung an (j,j+1),
    Paare mit Anregungselektroden ausgelassen -> 208 Werte."""
    ks, js = [], []
    for k in range(n_el):
        exc = {k, (k + 1) % n_el}
        for j in range(n_el):
            if {j, (j + 1) % n_el} & exc:
                continue
            ks.append(k)
            js.append(j)
    return np.array(ks), np.array(js)


KIDX, JIDX = measurement_pairs()
N_MEAS = len(KIDX)


# ==========================================================================
# Netz
# ==========================================================================
@dataclass
class Mesh:
    nodes: np.ndarray       # (N,2)
    tri: np.ndarray         # (E,3)
    area: np.ndarray        # (E,)
    grad: np.ndarray        # (E,3,2) Gradienten der Ansatzfunktionen
    centroid: np.ndarray    # (E,2)
    el_edges: list          # je Elektrode: (m,2) Knotenpaare
    delaunay: Delaunay


def make_disk_mesh(n_rings, n_boundary, el_width=0.5, n_el=N_EL):
    """Kreisnetz Radius 1 aus konzentrischen Ringen + Delaunay.
    el_width: Anteil der Elektrodenteilung, der von Elektroden bedeckt ist.
    n_boundary muss Vielfaches von n_el sein."""
    assert n_boundary % n_el == 0
    pts = [np.zeros((1, 2))]
    for i in range(1, n_rings + 1):
        r = i / n_rings
        n = n_boundary if i == n_rings else max(6, int(round(n_boundary * r)))
        phase = 0.0 if i == n_rings else 0.5 * (i % 2) * 2 * np.pi / n
        th = phase + 2 * np.pi * np.arange(n) / n
        pts.append(np.c_[r * np.cos(th), r * np.sin(th)])
    nodes = np.vstack(pts)
    dl = Delaunay(nodes)
    tri = dl.simplices.copy()
    p = nodes[tri]                                            # (E,3,2)
    D = np.concatenate([np.ones((len(tri), 3, 1)), p], axis=2)
    det = np.linalg.det(D)
    keep = np.abs(det) > 1e-12
    tri, p, D, det = tri[keep], p[keep], D[keep], det[keep]
    area = 0.5 * np.abs(det)
    inv = np.linalg.inv(D)                                    # Spalten = Koeff. von φ_i
    grad = np.transpose(inv[:, 1:3, :], (0, 2, 1))            # (E,3,2)
    centroid = p.mean(1)

    b0 = len(nodes) - n_boundary
    bidx = np.arange(b0, len(nodes))
    dth = 2 * np.pi / n_boundary
    half = 0.5 * el_width * 2 * np.pi / n_el
    el_edges = []
    for l in range(n_el):
        c = 2 * np.pi * l / n_el
        edges = []
        for m in range(n_boundary):
            mid = (m + 0.5) * dth
            d = (mid - c + np.pi) % (2 * np.pi) - np.pi
            if abs(d) < half - 1e-9:
                edges.append((bidx[m], bidx[(m + 1) % n_boundary]))
        assert edges, "Elektrode ohne Kante – n_boundary erhöhen"
        el_edges.append(np.array(edges))
    if dl.find_simplex(np.zeros((1, 2)))[0] < 0:
        raise RuntimeError("Netzfehler")
    return Mesh(nodes, tri, area, grad, centroid, el_edges, dl)


# ==========================================================================
# Vorwärtsmodell (CEM, lineare Dreiecke)
# ==========================================================================
class Forward:
    def __init__(self, mesh: Mesh, z=0.01):
        self.m = mesh
        N, L = len(mesh.nodes), N_EL
        self.N, self.L = N, L
        K0 = mesh.area[:, None, None] * mesh.grad @ np.transpose(mesh.grad, (0, 2, 1))
        self.K0 = K0.reshape(len(mesh.tri), 9)
        self.r_m = np.broadcast_to(mesh.tri[:, :, None], (len(mesh.tri), 3, 3)).reshape(-1, 9)
        self.c_m = np.broadcast_to(mesh.tri[:, None, :], (len(mesh.tri), 3, 3)).reshape(-1, 9)

        r, c, d = [], [], []
        for l, edges in enumerate(mesh.el_edges):
            for a, b in edges:
                h = np.linalg.norm(mesh.nodes[a] - mesh.nodes[b])
                r += [a, b, a, b]; c += [a, b, b, a]
                d += [h / 3 / z, h / 3 / z, h / 6 / z, h / 6 / z]
                for n_ in (a, b):
                    r += [n_, N + l]; c += [N + l, n_]; d += [-h / 2 / z, -h / 2 / z]
                r.append(N + l); c.append(N + l); d.append(h / z)
        g = N + L                                     # Lagrange: Σ U_l = 0
        for l in range(L):
            r += [g, N + l]; c += [N + l, g]; d += [1.0, 1.0]
        self.const = (np.array(r), np.array(c), np.array(d))
        self.size = N + L + 1
        rhs = np.zeros((self.size, L))
        for k in range(L):
            rhs[N + k, k] = 1.0
            rhs[N + (k + 1) % L, k] = -1.0
        self.rhs = rhs

    def solve(self, sigma):
        r0, c0, d0 = self.const
        data = np.concatenate([(sigma[:, None] * self.K0).ravel(), d0])
        rows = np.concatenate([self.r_m.ravel(), r0])
        cols = np.concatenate([self.c_m.ravel(), c0])
        A = sp.coo_matrix((data, (rows, cols)), shape=(self.size, self.size)).tocsc()
        X = spla.splu(A).solve(self.rhs)
        return X[:self.N], X[self.N:self.N + self.L]      # u (N,16), U (16,16)

    @staticmethod
    def measure(U):
        return U[JIDX, KIDX] - U[(JIDX + 1) % N_EL, KIDX]

    def jacobian(self, u):
        """dV/dσ_e = -∫_e ∇u_k · ∇u_j (Reziprozität)."""
        g = np.einsum("eid,eip->edp", self.m.grad, u[self.m.tri])     # (E,2,16)
        return -(self.m.area[None, :] *
                 np.einsum("edm,edm->me", g[:, :, KIDX], g[:, :, JIDX]))


# ==========================================================================
# Phantome
# ==========================================================================
def _place_circles(rng, n, rmin, rmax, rlim=0.95, gap=0.02, tries=400):
    out = []
    for _ in range(tries):
        if len(out) >= n:
            break
        r = rng.uniform(rmin, rmax)
        if rlim - r <= 0:
            continue
        rc = np.sqrt(rng.uniform()) * (rlim - r)
        th = rng.uniform(0, 2 * np.pi)
        c = np.array([rc * np.cos(th), rc * np.sin(th)])
        if all(np.hypot(*(c - c2)) > r + r2 + gap for c2, r2 in out):
            out.append((c, r))
    return out


def make_phantom(rng, kind, conductive=False, wall_film=0.03):
    """Gibt f(pts)->σ zurück (Wasser = 1, Gas = SIGMA_GAS).
    wall_film: Flüssigkeitsfilm an der Rohrwand (Anteil des Radius). Ohne Film
    können Elektroden komplett im Gas liegen -> Spannungen explodieren
    (reales System übersteuert)."""
    f0 = _make_phantom_raw(rng, kind, conductive)
    if wall_film <= 0:
        return f0

    def f(p):
        s = f0(p)
        s[np.sum(p ** 2, 1) > (1 - wall_film) ** 2] = 1.0
        return s
    return f


def _make_phantom_raw(rng, kind, conductive):
    def obj_sigma():
        if conductive and rng.random() < 0.5:
            return float(np.exp(rng.uniform(np.log(10.0), np.log(1e3))))
        return SIGMA_GAS

    if kind in ("circles", "bubbly"):
        if kind == "circles":
            cs = _place_circles(rng, rng.integers(1, 5), 0.08, 0.35)
        else:
            cs = _place_circles(rng, rng.integers(5, 31), 0.03, 0.09, gap=0.01)
        sv = [obj_sigma() if kind == "circles" else SIGMA_GAS for _ in cs]

        def f(p):
            s = np.ones(len(p))
            for (c, r), v in zip(cs, sv):
                s[np.sum((p - c) ** 2, 1) < r * r] = v
            return s
    elif kind == "stratified":                        # liegendes Rohr, Gas oben
        h, a = rng.uniform(-0.2, 0.85), rng.uniform(0, 0.08)
        w, ph = rng.uniform(2, 8), rng.uniform(0, 2 * np.pi)

        def f(p):
            s = np.ones(len(p))
            s[p[:, 1] > h + a * np.sin(w * p[:, 0] + ph)] = SIGMA_GAS
            return s
    elif kind == "annular":                           # Gaskern, Flüssigkeitsfilm
        rc = rng.uniform(0.45, 0.88)
        e = np.sqrt(rng.uniform()) * (0.95 - rc)
        th = rng.uniform(0, 2 * np.pi)
        c = e * np.array([np.cos(th), np.sin(th)])

        def f(p):
            s = np.ones(len(p))
            s[np.sum((p - c) ** 2, 1) < rc * rc] = SIGMA_GAS
            return s
    elif kind == "slug":                              # großer, länglicher Gasbereich
        a, b = rng.uniform(0.25, 0.65), rng.uniform(0.2, 0.5)
        al = rng.uniform(0, np.pi)
        c = np.array([rng.uniform(-0.3, 0.3), rng.uniform(0.0, 0.4)])
        R = np.array([[np.cos(al), np.sin(al)], [-np.sin(al), np.cos(al)]])

        def f(p):
            q = (p - c) @ R.T
            s = np.ones(len(p))
            s[(q[:, 0] / a) ** 2 + (q[:, 1] / b) ** 2 < 1] = SIGMA_GAS
            return s
    else:
        raise ValueError(kind)
    return f


def pixel_grid(n_px):
    x = -1 + (np.arange(n_px) + 0.5) * 2 / n_px
    X, Y = np.meshgrid(x, x)                 # Zeile = y, Spalte = x
    pts = np.c_[X.ravel(), Y.ravel()]
    mask = (X ** 2 + Y ** 2 < 1.0)
    return pts, mask


def element_sample_points(mesh):
    """Zentroid + 3 Punkte Richtung Ecken -> Teilvolumen-Mittelung."""
    c = mesh.centroid[:, None, :]
    v = mesh.nodes[mesh.tri]
    return np.concatenate([c, 0.5 * (c + v)], axis=1)        # (E,4,2)


# ==========================================================================
# Datengenerierung (parallel)
# ==========================================================================
_W = {}


def _init_worker(rings, nb, z, n_px, el_width, wall_film):
    mesh = make_disk_mesh(rings, nb, el_width)
    fwd = Forward(mesh, z)
    _, U0 = fwd.solve(np.ones(len(mesh.tri)))
    pts, mask = pixel_grid(n_px)
    _W.update(mesh=mesh, fwd=fwd, vref=Forward.measure(U0),
              sp=element_sample_points(mesh).reshape(-1, 2),
              pix=pts, mask=mask, n_px=n_px, film=wall_film)


def _gen_chunk(job):
    seeds, probs, conductive = job
    W = _W
    du, img, kind = [], [], []
    for s in seeds:
        rng = np.random.default_rng(s)
        ki = rng.choice(len(KINDS), p=probs)
        f = make_phantom(rng, KINDS[ki], conductive, W["film"])
        sig = f(W["sp"]).reshape(-1, 4).mean(1)
        _, U = W["fwd"].solve(sig)
        du.append(Forward.measure(U) - W["vref"])
        im = np.log(f(W["pix"])).reshape(W["n_px"], W["n_px"])
        im[~W["mask"]] = 0.0
        img.append(im)
        kind.append(ki)
    return (np.array(du, np.float32), np.array(img, np.float32), np.array(kind, np.int8))


def generate_dataset(args):
    probs = np.array([float(x) for x in args.kind_probs.split(",")])
    probs = probs / probs.sum()
    init = (args.fine_rings, args.fine_nb, args.z, args.n_px, args.el_width, args.wall_film)
    seeds = np.arange(args.n_samples) + 1000 * args.seed
    chunks = np.array_split(seeds, max(1, args.n_samples // 50))
    jobs = [(c, probs, args.conductive) for c in chunks]
    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=init) as ex:
            res = []
            for i, r in enumerate(ex.map(_gen_chunk, jobs)):
                res.append(r)
                _progress("Daten", (i + 1) / len(jobs), t0)
    else:
        _init_worker(*init)
        res = []
        for i, j in enumerate(jobs):
            res.append(_gen_chunk(j))
            _progress("Daten", (i + 1) / len(jobs), t0)
    print()
    if not _W:
        _init_worker(*init)
    du = np.concatenate([r[0] for r in res])
    img = np.concatenate([r[1] for r in res])
    kind = np.concatenate([r[2] for r in res])
    return dict(du=du, img=img, kind=kind, vref=_W["vref"].astype(np.float32))


def _progress(name, frac, t0):
    el = time.time() - t0
    eta = el / max(frac, 1e-9) - el
    print(f"\r{name}: {100 * frac:5.1f}%  ({el:5.0f}s, Rest ~{eta:5.0f}s)", end="", flush=True)


# ==========================================================================
# Rauschen
# ==========================================================================
def noise_sigma_np(du, vref, snr_db, mode):
    base = vref[None, :] if mode == "uref" else du
    rms = np.sqrt(np.mean(base ** 2, axis=1, keepdims=True))
    s = rms / 10 ** (snr_db / 20)
    return s * (math.sqrt(2) if mode == "uref" else 1.0)


def add_noise_np(du, vref, snr_db, mode, rng):
    return du + noise_sigma_np(du, vref, snr_db, mode) * rng.standard_normal(du.shape)


# ==========================================================================
# Klassische Rekonstruktion: Gauss-Newton + Tikhonov
# ==========================================================================
class GaussNewton:
    def __init__(self, mesh: Mesh, z, n_px, reg="tikhonov"):
        self.mesh, self.fwd = mesh, Forward(mesh, z)
        E = len(mesh.tri)
        u0, U0 = self.fwd.solve(np.ones(E))
        self.v0 = Forward.measure(U0)
        self.J0 = self.fwd.jacobian(u0)          # bei σ=1: dV/dlnσ = dV/dσ
        self.JTJ = self.J0.T @ self.J0
        self.scale = np.trace(self.JTJ) / E
        self.R = self._reg_matrix(reg)
        pts, self.mask = pixel_grid(n_px)
        self.n_px = n_px
        idx = mesh.delaunay.find_simplex(pts)
        # Simplex-Index der Delaunay -> Index nach Entfernen degenerierter Elemente
        tri_map = {tuple(sorted(t)): i for i, t in enumerate(mesh.tri)}
        el = np.array([tri_map.get(tuple(sorted(mesh.delaunay.simplices[i])), -1)
                       if i >= 0 else -1 for i in idx])
        miss = el < 0
        if miss.any():
            _, nn_ = cKDTree(mesh.centroid).query(pts[miss])
            el[miss] = nn_
        inside = self.mask.ravel()
        rows = np.where(inside)[0]
        self.raster = sp.csr_matrix((np.ones(len(rows)), (rows, el[inside])),
                                    shape=(n_px * n_px, E))

    def _reg_matrix(self, reg):
        E = len(self.mesh.tri)
        if reg == "tikhonov":
            return np.eye(E)
        if reg == "noser":
            return np.diag(np.diag(self.JTJ)) / self.scale
        if reg == "laplace":
            edge_el = {}
            for e, t in enumerate(self.mesh.tri):
                for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    edge_el.setdefault((min(a, b), max(a, b)), []).append(e)
            pairs = [v for v in edge_el.values() if len(v) == 2]
            r = [p[0] for p in pairs] + [p[1] for p in pairs]
            c = [p[1] for p in pairs] + [p[0] for p in pairs]
            A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(E, E)).tocsr()
            Lp = sp.diags(np.asarray(A.sum(1)).ravel()) - A
            return (Lp.T @ Lp).toarray() + 1e-3 * np.eye(E)
        raise ValueError(reg)

    def lam2(self, alpha):
        return alpha * self.scale

    def one_step_matrix(self, alpha):
        """Pixelbild = M @ du, M: (n_px², 208)."""
        A = self.JTJ + self.lam2(alpha) * self.R
        G = sla.solve(A, self.J0.T, assume_a="pos")
        return np.asarray(self.raster @ G)

    def iterative(self, du, alpha, n_iter=6, x_lim=(math.log(1e-5), math.log(1e3))):
        lam2 = self.lam2(alpha)
        E = len(self.mesh.tri)
        x = np.zeros(E)

        def residual(xx):
            s = np.exp(xx)
            u, U = self.fwd.solve(s)
            r = du - (Forward.measure(U) - self.v0)
            return r, u, s

        r, u, s = residual(x)
        f = r @ r + lam2 * x @ self.R @ x
        for _ in range(n_iter):
            J = self.fwd.jacobian(u) * s[None, :]
            A = J.T @ J + lam2 * self.R
            dx = sla.solve(A, J.T @ r - lam2 * (self.R @ x), assume_a="pos")
            t = 1.0
            while t > 1 / 32:
                xn = np.clip(x + t * dx, *x_lim)
                rn, un, sn = residual(xn)
                fn = rn @ rn + lam2 * xn @ self.R @ xn
                if fn < f:
                    break
                t *= 0.5
            if fn >= f:
                break
            x, r, u, s, f = xn, rn, un, sn, fn
        return np.asarray(self.raster @ x).reshape(self.n_px, self.n_px)


def linear_to_log(rec):
    """One-Step-GN schätzt Δσ (linearisiert um σ=1) -> ln σ = ln(1+Δσ)."""
    return np.log(np.clip(1.0 + rec, SIGMA_GAS, 1e3))


# ==========================================================================
# Metriken
# ==========================================================================
def compute_metrics(pred, gt, mask, thr, t_mu, t_s):
    """pred, gt: ln σ (n,H,W). MSE/RE/CC auf global standardisiertem ln σ."""
    m = mask.astype(bool)
    p = (pred[:, m] - t_mu) / t_s
    g = (gt[:, m] - t_mu) / t_s
    mse = ((p - g) ** 2).mean(1)
    re = np.linalg.norm(p - g, axis=1) / np.maximum(np.linalg.norm(g, axis=1), 1e-12)
    pc, gc = p - p.mean(1, keepdims=True), g - g.mean(1, keepdims=True)
    cc = (pc * gc).sum(1) / np.sqrt((pc ** 2).sum(1) * (gc ** 2).sum(1) + 1e-12)
    gp, gg = pred[:, m] < thr, gt[:, m] < GAS_THR_TRUE
    inter, union = (gp & gg).sum(1), (gp | gg).sum(1)
    iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    vf_err = np.abs(gp.mean(1) - gg.mean(1)) * 100
    return dict(mse=mse, re=re, cc=cc, iou=iou, void_err_pct=vf_err)


def calibrate_threshold(pred, gt, mask):
    """Gas-Schwelle pro Verfahren auf Validierungsdaten (max. mittlere IoU) –
    fair für Verfahren, die den Kontrast systematisch unterschätzen."""
    m = mask.astype(bool)
    gg = gt[:, m] < GAS_THR_TRUE
    pv = pred[:, m]
    lo = min(LOG_GAS, float(np.percentile(pv, 1)))
    best, best_thr = -1, GAS_THR_TRUE
    for thr in np.linspace(lo, -1e-3, 80):
        gp = pv < thr
        inter, union = (gp & gg).sum(1), (gp | gg).sum(1)
        iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0).mean()
        if iou > best:
            best, best_thr = iou, thr
    return float(best_thr)


# ==========================================================================
# Lernverfahren
# ==========================================================================
if TORCH:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    class DoubleConv(nn.Sequential):
        def __init__(self, ci, co):
            super().__init__(nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                             nn.Conv2d(co, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        """Klassisches U-Net, residual: Ausgabe = Eingangsbild + Korrektur."""
        def __init__(self, in_ch=1, base=32, depth=4):
            super().__init__()
            ch = [base * 2 ** i for i in range(depth + 1)]
            self.enc = nn.ModuleList([DoubleConv(in_ch if i == 0 else ch[i - 1], ch[i]) for i in range(depth)])
            self.bott = DoubleConv(ch[depth - 1], ch[depth])
            self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
            self.dec = nn.ModuleList([DoubleConv(2 * ch[i], ch[i]) for i in reversed(range(depth))])
            self.out = nn.Conv2d(ch[0], 1, 1)

        def forward(self, x):
            skips, h = [], x
            for e in self.enc:
                h = e(h)
                skips.append(h)
                h = F.max_pool2d(h, 2)
            h = self.bott(h)
            for up, dec, s in zip(self.up, self.dec, reversed(skips)):
                h = dec(torch.cat([up(h), s], 1))
            return x[:, :1] + self.out(h)

    class SpectralConv2d(nn.Module):
        def __init__(self, ci, co, m1, m2):
            super().__init__()
            self.m1, self.m2, self.co = m1, m2, co
            s = 1 / (ci * co)
            self.w1 = nn.Parameter(s * torch.randn(ci, co, m1, m2, 2))
            self.w2 = nn.Parameter(s * torch.randn(ci, co, m1, m2, 2))

        def forward(self, x):
            B, _, H, W = x.shape
            xf = torch.fft.rfft2(x)
            out = torch.zeros(B, self.co, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
            m1, m2 = self.m1, self.m2
            out[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :m1, :m2],
                                               torch.view_as_complex(self.w1))
            out[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -m1:, :m2],
                                                torch.view_as_complex(self.w2))
            return torch.fft.irfft2(out, s=(H, W))

    class FNO2d(nn.Module):
        """FNO (Li et al. 2021) auf dem GN-Bild + Koordinaten, residual."""
        def __init__(self, in_ch=1, width=32, modes=16, layers=4, pad=8):
            super().__init__()
            self.pad = pad
            self.lift = nn.Conv2d(in_ch + 2, width, 1)
            self.spec = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(layers)])
            self.w = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
            self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, 1, 1))

        def forward(self, x):
            B, _, H, W = x.shape
            gy, gx = torch.meshgrid(torch.linspace(-1, 1, H, device=x.device),
                                    torch.linspace(-1, 1, W, device=x.device), indexing="ij")
            h = self.lift(torch.cat([x, gx.expand(B, 1, H, W), gy.expand(B, 1, H, W)], 1))
            h = F.pad(h, [0, self.pad, 0, self.pad])
            for i, (s, w) in enumerate(zip(self.spec, self.w)):
                h = s(h) + w(h)
                if i < len(self.spec) - 1:
                    h = F.gelu(h)
            h = h[..., :H, :W]
            return x[:, :1] + self.proj(h)

    class TSSWrap(nn.Module):
        """TSS-ConvNet -> 64x64 (Ausgang 128x128 per AvgPool halbiert)."""
        def __init__(self, variant, n_px):
            super().__init__()
            from tss_convnet import TSSConvNet
            self.net = TSSConvNet(variant)
            self.n_px = n_px

        def forward(self, x):
            y = self.net(x)
            if isinstance(y, tuple):
                y = y[0][:, :1]
            return F.adaptive_avg_pool2d(y, self.n_px)

    class InputBuilder:
        """Erzeugt aus verrauschten Δu (B,208) die Netz-Eingänge."""
        def __init__(self, stats, M, n_px, mask, dev):
            from tss_convnet import to_relative_grid
            self.to_rel = to_relative_grid
            self.du_mu = torch.tensor(stats["du_mu"], device=dev)
            self.du_sd = torch.tensor(stats["du_sd"], device=dev)
            self.gn_mu, self.gn_sd = stats["gn_mu"], stats["gn_sd"]
            self.M = torch.tensor(M, dtype=torch.float32, device=dev)
            self.mask = torch.tensor(mask, dtype=torch.float32, device=dev)
            self.n_px = n_px

        def __call__(self, method, du):
            B = du.shape[0]
            if method == "tss_orig":                          # wie Paper: pro Sample
                z = (du - du.mean(1, keepdim=True)) / du.std(1, keepdim=True).clamp_min(1e-12)
                return z.reshape(B, 1, N_EL, -1)
            if method == "tss_plus":                          # global
                return self.to_rel((du - self.du_mu) / self.du_sd)
            img = (du @ self.M.T).reshape(B, 1, self.n_px, self.n_px)
            return (img - self.gn_mu) / self.gn_sd * self.mask

    def build_model(name, n_px):
        if name == "unet":
            return UNet()
        if name == "fno":
            return FNO2d()
        if name in ("tss_orig", "tss_plus"):
            return TSSWrap(name.split("_")[1], n_px)
        raise ValueError(name)

    def add_noise_t(du, vref_rms, snr_db, mode):
        if mode == "uref":
            s = vref_rms / 10 ** (snr_db / 20) * math.sqrt(2)
        else:
            s = du.pow(2).mean(1).sqrt() / 10 ** (snr_db / 20)
        return du + s[:, None] * torch.randn_like(du)

    def train_model(name, data, inp, args, dev, out_dir):
        torch.manual_seed(args.seed)
        model = build_model(name, args.n_px).to(dev)
        n_par = sum(p.numel() for p in model.parameters())
        print(f"\n[{name}] {n_par / 1e6:.2f} M Parameter")
        ckpt = os.path.join(out_dir, f"{name}.pt")
        if args.load and os.path.exists(ckpt):
            model.load_state_dict(torch.load(ckpt, map_location=dev))
            print(f"[{name}] geladen: {ckpt}")
            return model, n_par

        du_tr, t_tr = data["du_tr"], data["t_tr"]
        du_va, t_va = data["du_va_noisy"], data["t_va"]
        mask = inp.mask
        n = du_tr.shape[0]
        steps_ep = max(1, n // args.batch)
        total = steps_ep * args.epochs
        warm = steps_ep * min(5, max(1, args.epochs // 10))
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: 1.0 if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) + 1e-3)
        best, best_state = float("inf"), None
        vref_rms = data["vref_rms"]
        t0 = time.time()
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(n, device=dev)
            for it in range(steps_ep):
                idx = perm[it * args.batch:(it + 1) * args.batch]
                snr = torch.empty(len(idx), device=dev).uniform_(*args.snr_train)
                x = inp(name, add_noise_t(du_tr[idx], vref_rms, snr, args.noise_ref))
                y = model(x)
                loss = (((y - t_tr[idx]) ** 2) * mask).sum() / (mask.sum() * len(idx))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            vl = evaluate_loss(model, name, inp, du_va, t_va, args.batch)
            if vl < best:
                best = vl
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"[{name}] Epoche {ep + 1:3d}/{args.epochs}  train {loss.item():.4f}  "
                  f"val {vl:.4f}  ({time.time() - t0:.0f}s)")
        model.load_state_dict(best_state)
        torch.save(best_state, ckpt)
        return model, n_par

    @torch.no_grad()
    def predict(model, name, inp, du, batch):
        model.eval()
        out = []
        for i in range(0, du.shape[0], batch):
            out.append(model(inp(name, du[i:i + batch])))
        return torch.cat(out)

    @torch.no_grad()
    def evaluate_loss(model, name, inp, du, t, batch):
        y = predict(model, name, inp, du, batch)
        m = inp.mask
        return float((((y - t) ** 2) * m).sum() / (m.sum() * len(y)))


# ==========================================================================
# Hauptprogramm
# ==========================================================================
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", default="gn_tik,gn_iter,unet,fno,tss_orig,tss_plus")
    ap.add_argument("--classic-only", action="store_true")
    ap.add_argument("--quick", action="store_true", help="kleiner Schnelltest")
    ap.add_argument("--out", default="eit_results")
    ap.add_argument("--data", default=None, help="eigene/zwischengespeicherte Daten (.npz)")
    ap.add_argument("--n-samples", type=int, default=12000)
    ap.add_argument("--kind-probs", default="0.3,0.25,0.15,0.15,0.15",
                    help="Anteile " + ",".join(KINDS))
    ap.add_argument("--conductive", action="store_true", help="auch leitfähige Kreise (wie Paper)")
    ap.add_argument("--wall-film", type=float, default=0.03, help="Flüssigkeitsfilm an der Wand (Anteil Radius)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--n-px", type=int, default=64)
    ap.add_argument("--z", type=float, default=0.01, help="Kontaktimpedanz (normiert)")
    ap.add_argument("--el-width", type=float, default=0.5)
    ap.add_argument("--fine-rings", type=int, default=28)
    ap.add_argument("--fine-nb", type=int, default=192)
    ap.add_argument("--coarse-rings", type=int, default=16)
    ap.add_argument("--coarse-nb", type=int, default=128)
    ap.add_argument("--reg", default="tikhonov", choices=["tikhonov", "laplace", "noser"])
    ap.add_argument("--gn-iter-samples", type=int, default=60, help="Testsamples für gn_iter (langsam)")
    ap.add_argument("--gn-iter-steps", type=int, default=10)
    ap.add_argument("--noise-ref", default="uref", choices=["uref", "du"],
                    help="SNR bezogen auf Referenzspannung (realistisch) oder auf Δu (wie Paper)")
    ap.add_argument("--snr-train", type=float, nargs=2, default=[20.0, 60.0])
    ap.add_argument("--snr-test", type=float, nargs="+", default=[60.0, 40.0, 30.0, 20.0])
    ap.add_argument("--snr-calib", type=float, default=40.0, help="SNR für λ-Wahl und Schwellen")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default=None)
    ap.add_argument("--load", action="store_true", help="vorhandene Gewichte laden statt trainieren")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.quick:
        a.n_samples, a.epochs, a.gn_iter_samples = 300, 1, 4
        a.fine_rings, a.fine_nb, a.coarse_rings, a.coarse_nb = 16, 128, 10, 64
        a.snr_test = [40.0, 20.0]
    return a


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if args.classic_only or not TORCH:
        if not TORCH and not args.classic_only:
            print("PyTorch nicht gefunden -> nur klassische Verfahren.")
        methods = [m for m in methods if m in CLASSIC]

    # ---------------- Daten ----------------
    cache = args.data or os.path.join(args.out, "data.npz")
    if os.path.exists(cache):
        print(f"Lade Daten: {cache}")
        D = dict(np.load(cache))
        if "kind" not in D:
            D["kind"] = np.zeros(len(D["du"]), np.int8)
    else:
        print(f"Erzeuge {args.n_samples} Samples (feines Netz, {args.workers} Prozesse) ...")
        D = generate_dataset(args)
        np.savez_compressed(cache, **D)
    du, img, kind, vref = D["du"].astype(np.float64), D["img"], D["kind"], D["vref"].astype(np.float64)
    n_px = img.shape[-1]
    args.n_px = n_px
    _, mask = pixel_grid(n_px)
    N = len(du)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(N)
    n_va, n_te = max(1, N // 10), max(1, N // 10)
    i_va, i_te, i_tr = perm[:n_va], perm[n_va:n_va + n_te], perm[n_va + n_te:]
    print(f"Train {len(i_tr)}, Val {len(i_va)}, Test {len(i_te)}, Raster {n_px}x{n_px}")

    # identisches Rauschen für alle Verfahren
    du_va_noisy = add_noise_np(du[i_va], vref, args.snr_calib, args.noise_ref, np.random.default_rng(1))
    du_te_noisy = {s: add_noise_np(du[i_te], vref, s, args.noise_ref, np.random.default_rng(100 + int(s)))
                   for s in args.snr_test}
    img_te, img_va = img[i_te], img[i_va]

    # Normierung des Ziels (global, nur Pixel im Rohr)
    t_mu = float(img[i_tr][:, mask].mean())
    t_s = float(img[i_tr][:, mask].std())

    # ---------------- Klassik ----------------
    print("Gauss-Newton: Jacobi auf grobem Netz ...")
    coarse = make_disk_mesh(args.coarse_rings, args.coarse_nb, args.el_width)
    gn = GaussNewton(coarse, args.z, n_px, args.reg)
    print(f"  grobes Netz: {len(coarse.nodes)} Knoten, {len(coarse.tri)} Elemente")
    best_a, best_l = None, float("inf")
    for a in np.logspace(-7, 2, 19):
        M = gn.one_step_matrix(a)
        rec = linear_to_log((du_va_noisy @ M.T).reshape(-1, n_px, n_px))
        l = float(((rec - img_va)[:, mask] ** 2).mean())
        if l < best_l:
            best_a, best_l = a, l
    M = gn.one_step_matrix(best_a)
    print(f"  λ-Wahl: α = {best_a:.2e} (λ² = α·tr(JᵀJ)/E, Val-MSE {best_l:.3f})")

    preds, info = {}, {}
    ex_snr = 30.0 if 30.0 in args.snr_test else args.snr_test[len(args.snr_test) // 2]
    n_iter = min(args.gn_iter_samples, len(i_te))
    ex_idx = []
    for k in range(len(KINDS)):
        w = np.where(kind[i_te][:n_iter] == k)[0]
        if len(w):
            ex_idx.append(int(w[0]))

    if "gn_tik" in methods:
        rec_va = linear_to_log((du_va_noisy @ M.T).reshape(-1, n_px, n_px))
        thr = calibrate_threshold(rec_va, img_va, mask)
        preds["gn_tik"] = {}
        for s in args.snr_test:
            t0 = time.time()
            p = linear_to_log((du_te_noisy[s] @ M.T).reshape(-1, n_px, n_px))
            p[:, ~mask] = 0.0
            preds["gn_tik"][s] = p
            dt = (time.time() - t0) / len(i_te)
        info["gn_tik"] = dict(thr=thr, params=0, ms=1e3 * dt, n=len(i_te))

    if "gn_iter" in methods:
        n_cal = min(12, len(i_va))
        a_it, l_it, rec_va = None, float("inf"), None
        for fac in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):      # eigenes λ (ln σ-Skala)
            r_ = np.stack([gn.iterative(du_va_noisy[i], best_a * fac, args.gn_iter_steps)
                           for i in range(n_cal)])
            l_ = float(((r_ - img_va[:n_cal])[:, mask] ** 2).mean())
            if l_ < l_it:
                a_it, l_it, rec_va = best_a * fac, l_, r_
        print(f"  gn_iter: α = {a_it:.2e} (Val-MSE {l_it:.3f})")
        thr = calibrate_threshold(rec_va, img_va[:n_cal], mask)
        preds["gn_iter"] = {}
        for s in args.snr_test:
            t0 = time.time()
            out = []
            for i in range(n_iter):
                out.append(gn.iterative(du_te_noisy[s][i], a_it, args.gn_iter_steps))
                _progress(f"gn_iter SNR {s:.0f} dB", (i + 1) / n_iter, t0)
            print()
            preds["gn_iter"][s] = np.stack(out)
            dt = (time.time() - t0) / n_iter
        info["gn_iter"] = dict(thr=thr, params=0, ms=1e3 * dt, n=n_iter)

    # ---------------- Lernverfahren ----------------
    learned = [m for m in methods if m in LEARNED]
    if learned:
        dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"Gerät: {dev}")
        gn_tr = (du[i_tr] @ M.T).reshape(-1, n_px, n_px)
        stats = dict(du_mu=du[i_tr].mean(0).astype(np.float32),
                     du_sd=np.maximum(du[i_tr].std(0), 1e-12).astype(np.float32),
                     gn_mu=float(gn_tr[:, mask].mean()), gn_sd=float(gn_tr[:, mask].std()))
        inp = InputBuilder(stats, M, n_px, mask, dev)
        T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
        tnorm = lambda im: T((im - t_mu) / t_s)[:, None] * inp.mask
        data = dict(du_tr=T(du[i_tr]), t_tr=tnorm(img[i_tr]),
                    du_va_noisy=T(du_va_noisy), t_va=tnorm(img_va),
                    vref_rms=float(np.sqrt(np.mean(vref ** 2))))
        for name in learned:
            model, n_par = train_model(name, data, inp, args, dev, args.out)
            to_log = lambda y: y[:, 0].cpu().numpy() * t_s + t_mu
            rec_va = to_log(predict(model, name, inp, data["du_va_noisy"], args.batch))
            thr = calibrate_threshold(rec_va, img_va, mask)
            preds[name] = {}
            for s in args.snr_test:
                x = T(du_te_noisy[s])
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                y = predict(model, name, inp, x, args.batch)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                dt = (time.time() - t0) / len(x)
                p = to_log(y)
                p[:, ~mask] = 0.0
                preds[name][s] = p
            info[name] = dict(thr=thr, params=n_par, ms=1e3 * dt, n=len(i_te))
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    # ---------------- Auswertung ----------------
    rows = []
    for name, per_snr in preds.items():
        for s, p in per_snr.items():
            n = len(p)
            met = compute_metrics(p, img_te[:n], mask, info[name]["thr"], t_mu, t_s)
            kinds_te = kind[i_te][:n]
            for kn, sel in [("all", np.ones(n, bool))] + [(KINDS[k], kinds_te == k) for k in range(len(KINDS))]:
                if sel.sum() == 0:
                    continue
                rows.append(dict(method=name, snr_db=s, kind=kn, n=int(sel.sum()),
                                 **{k: float(v[sel].mean()) for k, v in met.items()},
                                 ms_per_sample=info[name]["ms"], params=info[name]["params"],
                                 gas_threshold=info[name]["thr"]))
    csv_path = os.path.join(args.out, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(dict(vars(args), alpha=best_a, methods=methods), f, indent=2)

    print("\n=== Ergebnisse (alle Phantome) ===")
    hdr = f"{'Verfahren':10s} {'SNR':>5s} {'n':>5s} {'MSE':>7s} {'RE':>6s} {'CC':>6s} {'IoU':>6s} {'ΔVoid%':>7s} {'ms':>8s}"
    print(hdr)
    for r in rows:
        if r["kind"] == "all":
            print(f"{r['method']:10s} {r['snr_db']:5.0f} {r['n']:5d} {r['mse']:7.3f} {r['re']:6.3f} "
                  f"{r['cc']:6.3f} {r['iou']:6.3f} {r['void_err_pct']:7.2f} {r['ms_per_sample']:8.2f}")
    if "gn_iter" in preds:
        print(f"(gn_iter nur auf den ersten {n_iter} Testsamples)")

    make_plots(rows, preds, img_te, mask, ex_idx, ex_snr, kind[i_te], args.out)
    print(f"\nGespeichert in {os.path.abspath(args.out)}: metrics.csv, metrics_vs_snr.png, examples.png")


def make_plots(rows, preds, img_te, mask, ex_idx, ex_snr, kinds_te, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(preds.keys())
    mets = [("cc", "CC"), ("re", "RE"), ("iou", "Gas-IoU"), ("void_err_pct", "|ΔVoid| [%-Punkte]")]
    fig, axs = plt.subplots(1, len(mets), figsize=(4.2 * len(mets), 3.6))
    for ax, (k, lab) in zip(axs, mets):
        for nm in names:
            rr = sorted([r for r in rows if r["method"] == nm and r["kind"] == "all"], key=lambda r: -r["snr_db"])
            ax.plot([r["snr_db"] for r in rr], [r[k] for r in rr], "o-", label=nm)
        ax.set_xlabel("SNR [dB]")
        ax.set_title(lab)
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "metrics_vs_snr.png"), dpi=150)
    plt.close(fig)

    if not ex_idx:
        return
    cols = ["Wahrheit"] + names
    fig, axs = plt.subplots(len(ex_idx), len(cols), figsize=(2.1 * len(cols), 2.1 * len(ex_idx)), squeeze=False)
    for r, i in enumerate(ex_idx):
        ims = [img_te[i]] + [preds[n][ex_snr][i] for n in names]
        for c, (im, title) in enumerate(zip(ims, cols)):
            a = np.where(mask, im, np.nan)
            axs[r, c].imshow(a, origin="lower", cmap="viridis", vmin=LOG_GAS, vmax=0.5)
            axs[r, c].set_xticks([])
            axs[r, c].set_yticks([])
            if r == 0:
                axs[r, c].set_title(title, fontsize=9)
        axs[r, 0].set_ylabel(KINDS[kinds_te[i]], fontsize=9)
    fig.suptitle(f"ln σ bei SNR {ex_snr:.0f} dB (gleiche Farbskala)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "examples.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
