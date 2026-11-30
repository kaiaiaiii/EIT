#!/usr/bin/env python3
"""
3D-EIT-Simulation: Vorwärtsproblem (FEM + Complete Electrode Model) und
Rekonstruktion (linearisierte Differenzbildgebung) in einem zylindrischen Rohr.

Geometrie (an sim.py angelehnt)
  * Rohr: Radius R = 6 cm, simulierter Abschnitt z = -10 ... +10 cm
  * 3 Elektrodenringe bei z = -5, 0, +5 cm, je 16 Elektroden (48 insgesamt)
  * Elektrode: 60 % des Umfangsabstands breit (~14 mm), 10 mm hoch

Physikalisches Modell (quasistatisch, rein resistiv)
  Im Rohrinneren Omega gilt die Kontinuitätsgleichung ohne Quellen
        div( sigma(x) grad u(x) ) = 0                                  (1)
  u  : elektrisches Potential [V],  sigma : Leitfähigkeit [S/m].
  Quasistatik ist gerechtfertigt, weil bei kHz-Frequenzen die Wellenlänge
  >> Rohrdurchmesser und (für Wasser) omega*eps << sigma ist.

  Randbedingungen: Complete Electrode Model (CEM, Somersalo/Cheney/Isaacson 1992)
     u + z_l sigma du/dn = U_l       auf Elektrode e_l                 (2)
     integral_{e_l} sigma du/dn dS = I_l                               (3)
     sigma du/dn = 0                 auf dem restlichen Rand (isolierend)
  z_l : Kontaktimpedanz [Ohm m^2], U_l : Elektrodenspannung [V],
  I_l : eingespeister Strom [A] mit sum_l I_l = 0.

  Schwache Form mit linearen Tetraederelementen (P1) liefert das System
     [ K + B   C ] [u]   [0]
     [ C^T     D ] [U] = [I]
  K_ij = int sigma grad(phi_i).grad(phi_j) dV                (Steifigkeit)
  B_ij = sum_l 1/z_l int_{e_l} phi_i phi_j dS                (Kontaktkopplung)
  C_il = -1/z_l int_{e_l} phi_i dS,   D_ll = |e_l| / z_l
  Das Potential ist nur bis auf eine Konstante bestimmt -> ein Knoten wird
  geerdet (u = 0); Messungen sind Differenzen und davon unabhängig.

Messprotokoll
  Nachbaranregung je Ring (wie im Paper Pechler/Sack/Pöschel): Strom I_AMP
  zwischen Elektrode k und k+1 desselben Rings -> 48 Anregungen.
  Gemessen werden alle 48 Nachbar-Differenzspannungen (alle Ringe), außer
  Paaren, die eine stromführende Elektrode enthalten.

Inverses Problem (Differenzbildgebung)
  Linearisierung um die homogene Referenz sigma_0:
     dV ~= J dsigma,   J_(d,m),e = dV_dm / dsigma_e
  Mit Reziprozität (Geselowitz) gilt für stückweise konstantes sigma
     J_(d,m),e = - int_e grad(u_d) . grad(u_m) dV / I_AMP              (4)
  u_d: Feld der Anregung d, u_m: Feld, wenn das Messpaar m selbst mit I_AMP
  angeregt wird. Da Mess- und Anregungspaare identisch sind, reichen
  48 Vorwärtslösungen.
  Rekonstruiert wird auf einem gröberen Prismengitter (Parameter p = Summe
  feiner Elemente), regularisiert nach Tikhonov mit NOSER-Prior:
     dsigma = (J^T J + lambda * diag(J^T J))^-1 J^T dV                (5)

Annahmen / Vereinfachungen
  * rein reelle Leitfähigkeit (keine Permittivität / Phase)
  * Rohrabschnitt oben und unten isolierend abgeschlossen (endlicher Ausschnitt)
  * Elektroden als ideale Leiter mit konstanter Kontaktimpedanz
  * Einschlüsse: Elementzugehörigkeit über den Elementschwerpunkt

Benötigt: numpy, scipy, matplotlib
Aufruf:   python3 eit3d_sim.py [--snr 60] [--lam 0.05] [--check] [--no-show]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay

# ======================= Parameter (SI-Einheiten) =======================
R = 0.06                        # Rohrradius [m]
Z_MIN, Z_MAX = -0.10, 0.10      # simulierter Rohrabschnitt [m]
N_PER_RING = 16                 # Elektroden pro Ring
RING_Z = (-0.05, 0.0, 0.05)     # Ringhöhen [m]
N_EL = N_PER_RING * len(RING_Z)
EL_W_FRAC = 0.6                 # Elektrodenbreite / Umfangsabstand
EL_H = 0.01                     # Elektrodenhöhe [m]

SIGMA_0 = 0.05                  # Leitfähigkeit Wasser [S/m] (~500 uS/cm)
Z_CONTACT = 5e-3                # Kontaktimpedanz [Ohm m^2] (Platzhalter, ~35 Ohm je Elektrode)
I_AMP = 5e-3                    # Anregungsstrom [A]

# Einschlüsse (Kugeln): Mittelpunkt [m], Radius [m], Leitfähigkeit [S/m]
INCLUSIONS = [
    dict(name="Luftblase (Isolator)", center=(0.025, 0.010, 0.030), radius=0.015, sigma=1e-4),
    dict(name="Leiter", center=(-0.020, -0.020, -0.030), radius=0.013, sigma=0.20),
]

# Netzauflösung
FINE_RINGS, EL_SEG, GAP_SEG = 8, 3, 2      # Vorwärtsnetz: Radialringe, Segmente je Elektrode / Lücke
COARSE_RINGS, COARSE_OUT = 5, 32           # Rekonstruktionsgitter (Querschnitt)
COARSE_DZ = 0.0125                         # Schichtdicke Rekonstruktionsgitter [m]

EL_ANGLE = 2 * np.pi * (np.arange(N_EL) % N_PER_RING) / N_PER_RING
EL_Z = np.array(RING_Z)[np.arange(N_EL) // N_PER_RING]
EL_HALF_ANGLE = EL_W_FRAC * np.pi / N_PER_RING


# ======================= Netzgenerierung =======================
def disk_mesh(n_rings, outer_angles):
    """Kreisscheibe aus konzentrischen Knotenringen, Delaunay-trianguliert.
    Die Außenknoten werden explizit vorgegeben, damit Elektrodenkanten exakt
    auf Netzknoten liegen (Elektrodenfläche wird dann exakt aufgelöst)."""
    n_out = len(outer_angles)
    pts = [np.zeros((1, 2))]
    for k in range(1, n_rings):
        r = R * k / n_rings
        n = max(6, int(round(n_out * k / n_rings)))
        a = 2 * np.pi * (np.arange(n) + 0.5 * (k % 2)) / n
        pts.append(np.column_stack([r * np.cos(a), r * np.sin(a)]))
    pts.append(np.column_stack([R * np.cos(outer_angles), R * np.sin(outer_angles)]))
    xy = np.vstack(pts)
    tri = Delaunay(xy).simplices
    p = xy[tri]
    area = 0.5 * np.abs(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    return xy, tri[area > 1e-10 * R ** 2]


def fine_outer_angles():
    """Außenknoten: EL_SEG Segmente auf jeder Elektrode, GAP_SEG in jeder Lücke."""
    ang = []
    step = 2 * np.pi / N_PER_RING
    for k in range(N_PER_RING):
        c = k * step
        ang.extend(c + np.linspace(-EL_HALF_ANGLE, EL_HALF_ANGLE, EL_SEG + 1))
        gap = np.linspace(c + EL_HALF_ANGLE, c + step - EL_HALF_ANGLE, GAP_SEG + 1)
        ang.extend(gap[1:-1])
    return np.mod(np.array(ang), 2 * np.pi)


def fine_z_levels():
    """Feiner (5 mm) im Elektrodenbereich, gröber (10 mm) an den Enden.
    Alle Elektrodenkanten (z_ring +- 5 mm) liegen auf dem 5-mm-Raster."""
    z = np.concatenate([np.linspace(Z_MIN, -0.07, 4), np.arange(-0.07, 0.07 + 1e-9, 0.005),
                        np.linspace(0.07, Z_MAX, 4)])
    return np.unique(np.round(z, 6))


def extrude(xy, tri, z):
    """Extrusion des Dreiecksnetzes zu Prismen, jedes Prisma -> 3 Tetraeder.
    Die Ecken jedes Dreiecks werden nach globalem Index sortiert (i<j<k);
    dann erhält jede Viereckseitenfläche die Diagonale 'kleinerer Index unten
    -> größerer Index oben'. Nachbarprismen teilen diese Regel, das Netz ist
    daher konform (keine hängenden Kanten)."""
    n2, nl = len(xy), len(z)
    nodes = np.column_stack([np.tile(xy, (nl, 1)), np.repeat(z, n2)])
    ts = np.sort(tri, axis=1)
    tets = []
    for l in range(nl - 1):
        i, j, k = (ts + l * n2).T
        ip, jp, kp = i + n2, j + n2, k + n2
        tets += [np.column_stack(c) for c in ((i, j, k, kp), (i, j, jp, kp), (i, ip, jp, kp))]
    return nodes, np.vstack(tets)


class Mesh:
    def __init__(self):
        xy, tri = disk_mesh(FINE_RINGS, fine_outer_angles())
        self.nodes, self.tets = extrude(xy, tri, fine_z_levels())
        X = self.nodes[self.tets]                       # (E,4,3)
        T = X[:, 1:] - X[:, [0]]                        # Kantenvektoren (E,3,3)
        # Baryzentrische Koordinaten: x = x0 + T^T lambda  =>  grad(lambda_i) = Spalte i von T^-1
        Tinv = np.linalg.inv(T)
        self.vol = np.abs(np.linalg.det(T)) / 6.0
        G = np.empty((len(T), 4, 3))
        G[:, 1:] = np.transpose(Tinv, (0, 2, 1))
        G[:, 0] = -G[:, 1:].sum(axis=1)                 # sum lambda_i = 1
        self.grad = G                                   # Gradienten der Formfunktionen
        self.centroid = X.mean(axis=1)
        # Element-"Formsteifigkeit"  S_e = vol_e * G_e G_e^T,  K = sum sigma_e S_e
        self.S = self.vol[:, None, None] * np.einsum("eij,ekj->eik", G, G)
        self._electrode_faces()

    def _electrode_faces(self):
        t = self.tets
        faces = np.sort(np.vstack([t[:, [0, 1, 2]], t[:, [0, 1, 3]], t[:, [0, 2, 3]], t[:, [1, 2, 3]]]), axis=1)
        uniq, cnt = np.unique(faces, axis=0, return_counts=True)
        bf = uniq[cnt == 1]                             # Randflächen kommen genau einmal vor
        P = self.nodes[bf]
        c = P.mean(axis=1)
        area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        wall = (c[:, 2] > Z_MIN + 1e-9) & (c[:, 2] < Z_MAX - 1e-9)
        phi = np.arctan2(c[:, 1], c[:, 0])
        self.el_faces, self.el_area = [], []
        for l in range(N_EL):
            dphi = np.angle(np.exp(1j * (phi - EL_ANGLE[l])))
            sel = wall & (np.abs(dphi) < EL_HALF_ANGLE) & (np.abs(c[:, 2] - EL_Z[l]) < EL_H / 2)
            self.el_faces.append((bf[sel], area[sel]))
            self.el_area.append(area[sel].sum())
        self.el_area = np.array(self.el_area)


# ======================= Vorwärtsmodell =======================
def drive_pairs():
    """Nachbarpaare (a, b) je Ring; Anregung: +I in a, -I aus b. Messung: U_a - U_b."""
    return np.array([(q * N_PER_RING + k, q * N_PER_RING + (k + 1) % N_PER_RING)
                     for q in range(len(RING_Z)) for k in range(N_PER_RING)])


PAIRS = drive_pairs()
# Maske gültiger Messungen: Messpaar teilt keine Elektrode mit dem Anregungspaar
MEAS_MASK = np.array([[len(set(PAIRS[d]) & set(PAIRS[m])) == 0 for m in range(len(PAIRS))]
                      for d in range(len(PAIRS))])


class Forward:
    def __init__(self, mesh, z_contact=Z_CONTACT):
        self.m = mesh
        N = len(mesh.nodes)
        rows, cols, vals = [], [], []
        # CEM-Randterme (unabhängig von sigma, einmal assemblieren)
        for l, (f, a) in enumerate(mesh.el_faces):
            # int_tri phi_i phi_j dS = |T|/12 (1 + delta_ij)
            loc = (a[:, None, None] / 12.0) * (np.ones((3, 3)) + np.eye(3)) / z_contact
            rows.append(np.repeat(f, 3, axis=1).ravel()); cols.append(np.tile(f, (1, 3)).ravel()); vals.append(loc.ravel())
            # C_il = -1/z int phi_i dS = -|T|/3 /z
            ci = np.repeat(-a / 3.0 / z_contact, 3)
            rows += [f.ravel(), np.full(f.size, N + l)]
            cols += [np.full(f.size, N + l), f.ravel()]
            vals += [ci, ci]
            rows.append([N + l]); cols.append([N + l]); vals.append([a.sum() / z_contact])
        self.N = N
        self.Abnd = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(N + N_EL, N + N_EL)).tocsc()
        t = mesh.tets
        self._r = np.repeat(t, 4, axis=1).ravel()
        self._c = np.tile(t, (1, 4)).ravel()
        # Rechte Seiten: Ströme der 48 Anregungen
        self.I = np.zeros((N_EL, len(PAIRS)))
        self.I[PAIRS[:, 0], np.arange(len(PAIRS))] = I_AMP
        self.I[PAIRS[:, 1], np.arange(len(PAIRS))] = -I_AMP

    def solve(self, sigma):
        """Löst alle Anregungen. Rückgabe: Knotenpotentiale u (N x 48), Elektrodenspannungen U (L x 48)."""
        K = sp.coo_matrix(((sigma[:, None, None] * self.m.S).ravel(), (self._r, self._c)),
                          shape=self.Abnd.shape).tocsc()
        A = (K + self.Abnd).tocsc()
        keep = np.arange(1, A.shape[0])                # Knoten 0 erden (u_0 = 0)
        lu = splu(A[keep][:, keep])
        rhs = np.vstack([np.zeros((self.N, len(PAIRS))), self.I])
        x = np.zeros_like(rhs)
        x[keep] = lu.solve(rhs[keep])
        u, U = x[:self.N], x[self.N:]
        return u, U - U.mean(axis=0)

    @staticmethod
    def measure(U):
        """V[d, m] = U_a(m) - U_b(m) unter Anregung d; nur gültige Messungen (Vektor)."""
        V = (U[PAIRS[:, 0]] - U[PAIRS[:, 1]]).T        # (Anregung, Messpaar)
        return V[MEAS_MASK]


# ======================= Rekonstruktionsgitter & Jacobi-Matrix =======================
class CoarseGrid:
    """Grobe Prismenparameter: (Querschnittsdreieck, z-Schicht)."""

    def __init__(self, mesh):
        self.xy, self.tri = disk_mesh(COARSE_RINGS, 2 * np.pi * np.arange(COARSE_OUT) / COARSE_OUT)
        self.z_edges = np.linspace(Z_MIN, Z_MAX, int(round((Z_MAX - Z_MIN) / COARSE_DZ)) + 1)
        self.nt, self.nl = len(self.tri), len(self.z_edges) - 1
        c = mesh.centroid
        dl = Delaunay(self.xy)
        # Delaunay-Simplex -> Index in self.tri (gleiche Reihenfolge, evtl. entfernte Splitter)
        simp = dl.find_simplex(c[:, :2])
        tri_c = self.xy[self.tri].mean(axis=1)
        lookup = {tuple(sorted(t)): i for i, t in enumerate(self.tri)}
        ti = np.array([lookup.get(tuple(sorted(dl.simplices[s])), -1) if s >= 0 else -1 for s in simp])
        # Feine Elemente außerhalb des einbeschriebenen Polygons -> nächstes Grobdreieck
        out = ti < 0
        if out.any():
            d = np.linalg.norm(c[out, None, :2] - tri_c[None], axis=2)
            ti[out] = d.argmin(axis=1)
        li = np.clip(np.searchsorted(self.z_edges, c[:, 2]) - 1, 0, self.nl - 1)
        self.elem_param = li * self.nt + ti
        self.np = self.nt * self.nl
        E = len(c)
        self.P = sp.csr_matrix((np.ones(E), (np.arange(E), self.elem_param)), shape=(E, self.np))
        w = self.P.T @ mesh.vol
        self.param_vol = w
        self.centroid = (self.P.T @ (mesh.vol[:, None] * c)) / np.maximum(w, 1e-30)[:, None]

    def average(self, mesh, field):
        """Volumengewichteter Mittelwert eines Elementfeldes je Parameter."""
        return (self.P.T @ (mesh.vol * field)) / np.maximum(self.param_vol, 1e-30)


def jacobian(mesh, u, grid):
    """Gl. (4): J_(d,m),p = -sum_{e in p} vol_e grad(u_d).grad(u_m) / I_AMP."""
    gu = np.einsum("eaj,ead->edj", mesh.grad, u[mesh.tets])     # (E, 48, 3) Feldgradienten
    rows = []
    for d in range(len(PAIRS)):
        dot = np.einsum("ej,emj->me", gu[:, d], gu) * mesh.vol  # (48, E)
        Jd = -(grid.P.T @ dot.T).T / I_AMP                       # (48, Np)
        rows.append(Jd[MEAS_MASK[d]])
    return np.vstack(rows)


def reconstruct(J, dV, lam):
    """Gl. (5): Tikhonov mit NOSER-Prior R = diag(J^T J)."""
    JtJ = J.T @ J
    Rm = np.diag(np.diag(JtJ))
    return np.linalg.solve(JtJ + lam * Rm, J.T @ dV)


# ======================= Phantom =======================
def phantom_sigma(mesh, inclusions=INCLUSIONS):
    sigma = np.full(len(mesh.tets), SIGMA_0)
    for inc in inclusions:
        inside = np.linalg.norm(mesh.centroid - np.array(inc["center"]), axis=1) < inc["radius"]
        sigma[inside] = inc["sigma"]
    return sigma


# ======================= Visualisierung =======================
def plot_results(mesh, grid, sig_true_c, recon, V_ref, dV_clean, dV_noisy, out_png, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    fig = plt.figure(figsize=(17, 10))
    fig.suptitle("3D-EIT: Rohr Ø %.0f cm, %d Elektroden (3 Ringe), Nachbaranregung %.0f mA"
                 % (2 * R * 100, N_EL, I_AMP * 1e3), fontsize=13)
    true_d = sig_true_c - SIGMA_0
    vmax_t = np.abs(true_d).max()
    vmax_r = np.abs(recon).max()

    def cylinder(ax):
        a = np.linspace(0, 2 * np.pi, 80)
        for z in (Z_MIN, Z_MAX):
            ax.plot(R * np.cos(a), R * np.sin(a), z, color="0.6", lw=0.8)
        for a0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            ax.plot([R * np.cos(a0)] * 2, [R * np.sin(a0)] * 2, [Z_MIN, Z_MAX], color="0.85", lw=0.6)
        ax.scatter(R * np.cos(EL_ANGLE), R * np.sin(EL_ANGLE), EL_Z, c="goldenrod", s=18, marker="s",
                   depthshade=False, label="Elektroden")
        ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_zlim(Z_MIN, Z_MAX)
        ax.set_box_aspect((2 * R, 2 * R, Z_MAX - Z_MIN))
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")

    def spheres(ax, alpha, wire):
        u, v = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
        for inc in INCLUSIONS:
            cx, cy, cz = inc["center"]; r = inc["radius"]
            col = "tab:blue" if inc["sigma"] < SIGMA_0 else "tab:red"
            X, Y, Z = cx + r * np.cos(u) * np.sin(v), cy + r * np.sin(u) * np.sin(v), cz + r * np.cos(v)
            if wire:
                ax.plot_wireframe(X, Y, Z, color=col, lw=0.4, alpha=alpha)
            else:
                ax.plot_surface(X, Y, Z, color=col, alpha=alpha, linewidth=0)

    # (1) wahres Phantom in 3D
    ax = fig.add_subplot(2, 3, 1, projection="3d")
    cylinder(ax); spheres(ax, 0.8, wire=False)
    ax.set_title("Phantom (blau: Isolator, rot: Leiter)")

    # (2) Rekonstruktion in 3D: Parameter mit |dsigma| > 35 % des Maximums
    ax = fig.add_subplot(2, 3, 2, projection="3d")
    cylinder(ax); spheres(ax, 0.25, wire=True)
    sel = np.abs(recon) > 0.35 * vmax_r
    c = grid.centroid[sel]
    sc = ax.scatter(c[:, 0], c[:, 1], c[:, 2], c=recon[sel], cmap="RdBu_r",
                    norm=TwoSlopeNorm(0, -vmax_r, vmax_r), s=25, alpha=0.8, depthshade=False)
    fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1, label="Δσ rekonstruiert [S/m]")
    ax.set_title("Rekonstruktion (|Δσ| > 35 % max)\nDrahtgitter = wahre Einschlüsse")

    # (3) Messdaten
    ax = fig.add_subplot(2, 3, 3)
    ax.plot(dV_noisy * 1e3, lw=0.5, color="0.6", label="mit Rauschen")
    ax.plot(dV_clean * 1e3, lw=0.8, color="tab:purple", label="rauschfrei")
    ax.set_xlabel("Messung (Anregung × Messpaar)")
    ax.set_ylabel("ΔV = V − V_ref [mV]")
    ax.set_title("Differenzspannungen (|V_ref| bis %.2f V)" % np.abs(V_ref).max())
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (4-6) Querschnitte an den Schichten durch die Einschlussmittelpunkte und z = 0
    slice_z = sorted({inc["center"][2] for inc in INCLUSIONS} | {0.0})[:3]
    for i, zs in enumerate(slice_z):
        ax = fig.add_subplot(2, 3, 4 + i)
        layer = np.clip(np.searchsorted(grid.z_edges, zs) - 1, 0, grid.nl - 1)
        vals = recon[layer * grid.nt:(layer + 1) * grid.nt]
        tp = ax.tripcolor(grid.xy[:, 0], grid.xy[:, 1], grid.tri, facecolors=vals, cmap="RdBu_r",
                          norm=TwoSlopeNorm(0, -vmax_r, vmax_r), edgecolors="none")
        a = np.linspace(0, 2 * np.pi, 100)
        ax.plot(R * np.cos(a), R * np.sin(a), "k", lw=1)
        for inc in INCLUSIONS:
            dz = zs - inc["center"][2]
            if abs(dz) < inc["radius"]:
                rr = np.sqrt(inc["radius"] ** 2 - dz ** 2)
                ax.plot(inc["center"][0] + rr * np.cos(a), inc["center"][1] + rr * np.sin(a), "k--", lw=1.2)
        ring = [q for q, zr in enumerate(RING_Z) if abs(zr - zs) < COARSE_DZ]
        ax.scatter(R * np.cos(EL_ANGLE[:N_PER_RING]), R * np.sin(EL_ANGLE[:N_PER_RING]),
                   c="goldenrod" if ring else "0.8", s=20, marker="s")
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("Schnitt z = %+.1f cm (Schicht %.1f…%.1f cm)\n-- = wahrer Einschluss"
                     % (zs * 100, grid.z_edges[layer] * 100, grid.z_edges[layer + 1] * 100), fontsize=10)
        fig.colorbar(tp, ax=ax, shrink=0.8, label="Δσ [S/m]")

    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    print("Grafik gespeichert:", out_png)
    if show:
        plt.show()


# ======================= Hauptprogramm =======================
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--snr", type=float, default=60.0, help="Signal-Rausch-Abstand der Messung [dB]")
    ap.add_argument("--lam", type=float, default=0.05, help="Regularisierungsparameter lambda")
    ap.add_argument("--check", action="store_true", help="Jacobi-Matrix per finiter Differenz prüfen")
    ap.add_argument("--no-show", action="store_true", help="Kein Fenster öffnen, nur PNG speichern")
    ap.add_argument("--out", default=str(Path(__file__).with_name("eit3d_ergebnis.png")))
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    t0 = time.time()
    mesh = Mesh()
    print("Netz: %d Knoten, %d Tetraeder, Volumen %.4e m^3 (exakt Zylinder: %.4e)"
          % (len(mesh.nodes), len(mesh.tets), mesh.vol.sum(), np.pi * R ** 2 * (Z_MAX - Z_MIN)))
    print("Elektrodenfläche: %.3e m^2 (Soll %.3e m^2, Polygonnäherung)"
          % (mesh.el_area.mean(), 2 * EL_HALF_ANGLE * R * EL_H))
    fwd = Forward(mesh)
    grid = CoarseGrid(mesh)
    print("Rekonstruktionsgitter: %d Parameter (%d Dreiecke x %d Schichten)" % (grid.np, grid.nt, grid.nl))

    # --- Referenz (homogenes Wasser) ---
    sigma0 = np.full(len(mesh.tets), SIGMA_0)
    u0, U0 = fwd.solve(sigma0)
    V_ref = fwd.measure(U0)
    # Plausibilität: Reziprozität V[d,m] = V[m,d] und Stromerhaltung
    Vfull = (U0[PAIRS[:, 0]] - U0[PAIRS[:, 1]]).T
    print("Reziprozitätsfehler max|V - V^T|/max|V| = %.1e" % (np.abs(Vfull - Vfull.T).max() / np.abs(Vfull).max()))
    print("Messungen: %d, Vorwärtslösung + Netz: %.1f s" % (len(V_ref), time.time() - t0))

    # --- Phantom ---
    sigma = phantom_sigma(mesh)
    _, U1 = fwd.solve(sigma)
    V_obj = fwd.measure(U1)
    dV_clean = V_obj - V_ref
    noise = np.sqrt(np.mean(V_ref ** 2)) * 10 ** (-args.snr / 20)
    dV = (V_obj + noise * rng.standard_normal(V_obj.shape)) - (V_ref + noise * rng.standard_normal(V_ref.shape))
    print("max|ΔV| = %.2f mV, Rauschen σ = %.3f mV (SNR %.0f dB)" % (np.abs(dV_clean).max() * 1e3, noise * 1e3, args.snr))

    # --- Jacobi-Matrix ---
    t1 = time.time()
    J = jacobian(mesh, u0, grid)
    print("Jacobi-Matrix %s in %.1f s" % (J.shape, time.time() - t1))

    if args.check:
        p = int(np.argmax(np.abs(J).sum(axis=0)))      # empfindlichster Parameter
        h = 1e-4 * SIGMA_0
        sp_ = sigma0.copy(); sp_[grid.elem_param == p] += h
        _, Uh = fwd.solve(sp_)
        fd = (fwd.measure(Uh) - V_ref) / h
        print("Jacobi-Check (Parameter %d): rel. Fehler zur finiten Differenz = %.2e"
              % (p, np.linalg.norm(fd - J[:, p]) / np.linalg.norm(fd)))

    # --- Rekonstruktion ---
    recon = reconstruct(J, dV, args.lam)
    sig_true_c = grid.average(mesh, sigma)
    true_d = sig_true_c - SIGMA_0
    corr = np.corrcoef(true_d, recon)[0, 1]
    print("Korrelation wahres/rekonstruiertes Δσ: %.2f" % corr)
    for inc in INCLUSIONS:
        sign = np.sign(inc["sigma"] - SIGMA_0)
        r = sign * recon
        sel = r > 0.35 * r.max()
        # Nur Parameter in der Nähe dieses Einschlusses (gleiches Vorzeichen) gewichten
        near = sel & (np.linalg.norm(grid.centroid - np.array(inc["center"]), axis=1) < 0.04)
        if near.any():
            w = r[near] * grid.param_vol[near]
            pos = (grid.centroid[near] * w[:, None]).sum(0) / w.sum()
            print("  %-22s Schwerpunkt rekonstruiert (%+.3f, %+.3f, %+.3f) m, Abweichung %.1f mm"
                  % (inc["name"], *pos, 1e3 * np.linalg.norm(pos - np.array(inc["center"]))))
        else:
            print("  %-22s nicht gefunden" % inc["name"])
    print("Gesamtlaufzeit: %.1f s" % (time.time() - t0))

    plot_results(mesh, grid, sig_true_c, recon, V_ref, dV_clean, dV, args.out, not args.no_show)


if __name__ == "__main__":
    main()
