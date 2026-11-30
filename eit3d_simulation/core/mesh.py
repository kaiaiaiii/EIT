"""
mesh.py - structured tetrahedral mesh of the pipe section.

Construction
  1. Cross-section: concentric node rings (graded towards the wall) + prescribed boundary nodes,
     Delaunay-triangulated. Boundary nodes lie exactly on all electrode edges, so the electrode
     area is resolved without approximation in angle.
  2. Extrusion along z through layers that contain every electrode's upper/lower edge.
  3. Every prism is split into 3 tetrahedra. Vertices of each triangle are sorted by global
     index; then every quadrilateral side face gets the diagonal "lower index bottom -> higher
     index top" from both adjacent prisms -> conforming mesh without hanging edges.
"""
import numpy as np
from scipy.spatial import Delaunay

from .config import MeshSpec
from .electrodes import Electrodes


def disk_mesh(R, n_rings, boundary_angles, grading=1.0):
    """Disk triangulation; returns (xy (n,2), tri (m,3))."""
    n_out = len(boundary_angles)
    pts = [np.zeros((1, 2))]
    for k in range(1, n_rings):
        s = k / n_rings
        r = R * s ** grading
        n = max(6, int(round(n_out * r / R)))
        a = 2 * np.pi * (np.arange(n) + 0.5 * (k % 2)) / n
        pts.append(np.column_stack([r * np.cos(a), r * np.sin(a)]))
    pts.append(np.column_stack([R * np.cos(boundary_angles), R * np.sin(boundary_angles)]))
    xy = np.vstack(pts)
    tri = Delaunay(xy).simplices
    p = xy[tri]
    area = 0.5 * np.abs(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    return xy, tri[area > 1e-10 * R ** 2]


def boundary_angles(el: Electrodes, spec: MeshSpec):
    """Boundary node angles: all electrode edges, electrodes split into el_seg parts, gaps <= max_arc."""
    br = np.unique(np.round(el.edge_angles(), 9))
    br = np.append(br, br[0] + 2 * np.pi)
    out = []
    step_el = 2 * el.half_angle / spec.el_seg
    step_gap = spec.max_arc / el.radius
    for a, b in zip(br[:-1], br[1:]):
        mid = 0.5 * (a + b)
        on_el = np.any(np.abs(np.angle(np.exp(1j * (mid - el.angle)))) < el.half_angle)
        n = max(1, int(np.ceil((b - a) / (step_el if on_el else step_gap) - 1e-9)))
        out.extend(a + (b - a) * np.arange(n) / n)
    return np.mod(np.array(out), 2 * np.pi)


def z_levels(el: Electrodes, length, spec: MeshSpec):
    zr = np.array(sorted({r.z for r in el.rings}))
    hh = el.half_height
    z0, z1 = -length / 2, length / 2
    br = {z0, z1, zr[0] - hh - spec.near_band, zr[-1] + hh + spec.near_band}
    for z in zr:
        br |= {z - hh, z + hh}
    br = np.array(sorted(b for b in br if z0 <= b <= z1))
    out = []
    for a, b in zip(br[:-1], br[1:]):
        mid = 0.5 * (a + b)
        if np.min(np.abs(mid - zr)) < hh:
            step = spec.dz_el
        elif zr[0] - hh - spec.near_band <= mid <= zr[-1] + hh + spec.near_band:
            step = spec.dz_near
        else:
            step = spec.dz_far
        n = max(1, int(np.ceil((b - a) / step - 1e-9)))
        out.extend(a + (b - a) * np.arange(n) / n)
    out.append(z1)
    return np.array(out)


def extrude(xy, tri, z):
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
    """P1 tetrahedral mesh with precomputed shape-function gradients and electrode surface faces."""

    def __init__(self, el: Electrodes, length, spec: MeshSpec):
        self.el, self.length, self.spec = el, length, spec
        self.R = el.radius
        self.xy, self.tri = disk_mesh(self.R, spec.n_radial, boundary_angles(el, spec), spec.radial_grading)
        self.z = z_levels(el, length, spec)
        self.nodes, self.tets = extrude(self.xy, self.tri, self.z)
        X = self.nodes[self.tets]                              # (E, 4, 3)
        T = X[:, 1:] - X[:, [0]]
        det = np.linalg.det(T)
        self.vol = np.abs(det) / 6.0
        G = np.empty((len(T), 4, 3))
        G[:, 1:] = np.transpose(np.linalg.inv(T), (0, 2, 1))  # grad(lambda_i) = row i of T^-T
        G[:, 0] = -G[:, 1:].sum(axis=1)
        self.grad = G
        self.centroid = X.mean(axis=1)
        # unit-conductivity element stiffness  S_e = vol_e G_e G_e^T ;  K(sigma) = sum sigma_e S_e
        self.S = self.vol[:, None, None] * np.einsum("eij,ekj->eik", G, G)
        self._electrode_faces()

    @property
    def n_nodes(self):
        return len(self.nodes)

    @property
    def n_elem(self):
        return len(self.tets)

    def _electrode_faces(self):
        t = self.tets
        faces = np.sort(np.vstack([t[:, [0, 1, 2]], t[:, [0, 1, 3]], t[:, [0, 2, 3]], t[:, [1, 2, 3]]]), axis=1)
        uniq, cnt = np.unique(faces, axis=0, return_counts=True)
        bf = uniq[cnt == 1]
        P = self.nodes[bf]
        c = P.mean(axis=1)
        area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        z0, z1 = self.z[0], self.z[-1]
        wall = (c[:, 2] > z0 + 1e-9) & (c[:, 2] < z1 - 1e-9)
        phi = np.arctan2(c[:, 1], c[:, 0])
        el = self.el
        self.el_faces, self.el_area = [], np.zeros(el.n)
        for l in range(el.n):
            dphi = np.angle(np.exp(1j * (phi - el.angle[l])))
            sel = wall & (np.abs(dphi) < el.half_angle) & (np.abs(c[:, 2] - el.z[l]) < el.half_height)
            self.el_faces.append((bf[sel], area[sel]))
            self.el_area[l] = area[sel].sum()
        if np.any(self.el_area == 0):
            raise RuntimeError("electrode without surface faces - mesh too coarse")

    def summary(self):
        return (f"{self.n_nodes} nodes, {self.n_elem} tets, volume {self.vol.sum()*1e6:.1f} cm^3 "
                f"(cylinder {np.pi*self.R**2*self.length*1e6:.1f}), electrode area "
                f"{self.el_area.mean()*1e6:.1f} mm^2 (nominal {4*self.el.half_angle*self.R*self.el.half_height*1e6:.1f})")
