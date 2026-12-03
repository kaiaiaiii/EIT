"""P1/P2 tetrahedral complete electrode model (CEM), scipy sparse direct solve.

Time convention Re(U exp(+i omega t)); gamma = sigma + i omega epsilon.
Positive electrode current enters the electrolyte. Contact z is in ohm m^2.
The weak form is integral gamma grad(u).grad(v) + sum integral (u-U)(v-V)/z.
All experiments share one factorization; one electrode potential fixes the gauge.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import bmat, csc_matrix, diags
from scipy.sparse.linalg import splu
from skfem import MeshTet, Basis, FacetBasis, ElementTetP1, ElementTetP2, BilinearForm, LinearForm, asm
from skfem.helpers import dot, grad

EPSILON_0 = 8.8541878128e-12


def tetra_geometry(mesh):
    p = mesh.points[mesh.tetrahedra]
    edge = np.transpose(p[:, 1:]-p[:, :1], (0, 2, 1))
    determinant = np.linalg.det(edge)
    volumes = np.abs(determinant)/6
    if np.any(volumes <= np.finfo(float).eps*np.max(volumes)):
        raise ValueError("Degenerate tetrahedra")
    inverse = np.linalg.inv(edge)
    gradients = np.concatenate((-inverse.sum(axis=1, keepdims=True), inverse), axis=1)
    return volumes, gradients


def triangle_areas(points, triangles):
    p = points[triangles]
    return np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)/2


@dataclass
class Solution:
    node_potential: np.ndarray       # experiment, node; computational gauge
    dof_potential: np.ndarray        # experiment, FEM degree of freedom (P2 includes edges)
    electrode_potential: np.ndarray  # experiment, physical electrode; same gauge
    currents: np.ndarray             # experiment, physical electrode
    recovered_currents: np.ndarray
    residual_relative: float
    current_error_relative: float


class CEMSystem:
    """Supports a scalar or one complex admittivity per tetrahedron."""
    def __init__(self, mesh, admittivity, contact_impedance, gauge_electrode=0, order=2):
        self.mesh = mesh
        if order not in (1, 2):
            raise ValueError("FEM order must be 1 or 2")
        self.order = order
        fem_mesh = MeshTet(np.ascontiguousarray(mesh.points.T),
                           np.ascontiguousarray(mesh.tetrahedra.T), sort_t=False)
        element = ElementTetP1() if order == 1 else ElementTetP2()
        self.basis = Basis(fem_mesh, element, intorder=4)
        self.n = int(self.basis.N)
        self.e = len(mesh.electrodes)
        self.gamma = np.broadcast_to(np.asarray(admittivity), (len(mesh.tetrahedra),)).copy()
        self.z = np.broadcast_to(np.asarray(contact_impedance), (self.e,)).copy()
        if not np.isfinite(self.gamma).all() or np.any(self.gamma.real <= 0):
            raise ValueError("Admittivity must be finite with positive real part")
        if not np.isfinite(self.z).all() or np.any(self.z.real <= 0):
            raise ValueError("Contact impedance must be finite with positive real part")
        if not 0 <= gauge_electrode < self.e:
            raise ValueError("Invalid gauge electrode")
        self.gauge_electrode = gauge_electrode
        self.volumes, _ = tetra_geometry(mesh)
        dtype = np.result_type(self.gamma, self.z, float)

        @BilinearForm(dtype=dtype)
        def stiffness(u, v, w):
            return w.gamma*dot(grad(u), grad(v))

        @BilinearForm(dtype=dtype)
        def surface_mass(u, v, w):
            return u*v

        @LinearForm(dtype=dtype)
        def surface_integral(v, w):
            return v

        A = asm(stiffness, self.basis, gamma=self.gamma[:, None])
        facet_index = {tuple(face): i for i, face in enumerate(np.sort(fem_mesh.facets.T, axis=1))}
        self.areas = np.zeros(self.e)
        self.surface_integrals = []
        for k, tri in enumerate(mesh.electrodes):
            areas = triangle_areas(mesh.points, tri)
            self.areas[k] = areas.sum()
            if self.areas[k] <= 0:
                raise ValueError(f"Electrode {k} has no area")
            indices = np.array([facet_index[tuple(face)] for face in np.sort(tri, axis=1)])
            facet_basis = FacetBasis(fem_mesh, element, facets=indices, intorder=4)
            b = asm(surface_integral, facet_basis)
            self.surface_integrals.append(b)
            A = A + asm(surface_mass, facet_basis)/self.z[k]
        B = csc_matrix(-np.stack(self.surface_integrals, axis=1)/self.z)
        matrix = bmat([[A, B], [B.T, diags(self.areas/self.z)]], format="csc")
        matrix.sum_duplicates()
        self.matrix = matrix
        self.free = np.delete(np.arange(self.n+self.e), self.n+gauge_electrode)
        self.factor = splu(matrix[self.free][:, self.free])

    def solve(self, currents):
        currents = np.atleast_2d(np.asarray(currents))
        if currents.shape[1] != self.e or not np.isfinite(currents).all():
            raise ValueError("currents must have shape (experiments, physical electrodes)")
        scale = np.max(np.abs(currents), axis=1)
        if np.any(scale == 0) or np.any(np.abs(currents.sum(axis=1)) > 1e-12*scale):
            raise ValueError("Each experiment needs a nonzero, balanced current pattern")
        dtype = np.result_type(self.matrix.dtype, currents.dtype)
        rhs = np.zeros((self.n+self.e, len(currents)), dtype=dtype)
        rhs[self.n:] = currents.T
        x = np.zeros_like(rhs)
        if np.iscomplexobj(rhs) and not np.iscomplexobj(self.matrix.data):
            x[self.free] = self.factor.solve(rhs[self.free].real) + 1j*self.factor.solve(rhs[self.free].imag)
        else:
            x[self.free] = self.factor.solve(rhs[self.free])
        u, U = x[:self.n].T, x[self.n:].T
        integrated_u = np.stack([u@b for b in self.surface_integrals], axis=1)
        recovered = (U*self.areas-integrated_u)/self.z
        residual = float(np.linalg.norm(self.matrix@x-rhs)/np.linalg.norm(rhs))
        current_error = float(np.max(np.abs(recovered-currents))/np.max(scale))
        return Solution(u[:, :len(self.mesh.points)], u, U, currents, recovered, residual, current_error)


def parameters(cfg):
    medium, contact = cfg["medium"], cfg["contact"]
    gamma = medium["conductivity_s_per_m"]
    z = np.asarray(contact["real_ohm_m2"])
    if cfg["physics"]["complex_enabled"]:
        gamma += 1j*2*np.pi*cfg["protocol"]["frequency_hz"]*EPSILON_0*medium["relative_permittivity"]
        z = z + 1j*np.asarray(contact["imag_ohm_m2"])
    return gamma, z


def protocol_currents(cfg):
    active = np.array(cfg["protocol"]["active_physical_electrodes"])
    current = cfg["protocol"]["current_peak_a"]
    patterns = np.zeros((len(active), cfg["geometry"]["electrode_count"]))
    patterns[np.arange(len(active)), active] = -current
    patterns[np.arange(len(active)), np.roll(active, -1)] = current
    return patterns


def measurement_arrays(solution, cfg):
    active = np.asarray(cfg["protocol"]["active_physical_electrodes"])
    m = len(active)
    ground = solution.electrode_potential[np.arange(m), active]
    all_v = solution.electrode_potential-ground[:, None]
    v = all_v[:, active].astype(np.complex128)
    v[np.arange(m), np.arange(m)] = 0  # mathematical ground, no subtraction roundoff
    source = v[np.arange(m), (np.arange(m)+1) % m]
    if np.any(np.abs(source) < 1e-15):
        raise ValueError("Source electrode voltage too small for phase reference")
    phase = np.angle(v/source[:, None])
    valid = np.abs(v) > 1e-12*np.max(np.abs(v), axis=1, keepdims=True)
    # At zero voltage the phase is undefined. Store numeric zero for compatibility
    # with old AP readers, accompanied by a separate validity mask in results.npz.
    phase[~valid] = 0
    ap = np.stack((np.abs(v), phase), axis=-1)
    legacy_mask = np.ones((m, m), dtype=bool)
    for offset in (-1, 0, 1):
        legacy_mask[np.arange(m), (np.arange(m)+offset) % m] = False
    return {"voltage_complex_v": v, "voltage_all_physical_v": all_v.astype(complex),
            "amplitude_peak_v": ap[..., 0], "phase_relative_rad": phase,
            "phase_valid": valid, "ap": ap, "amplitude_source_normalized": np.abs(v/source[:, None]),
            "transfer_impedance_ohm": v/cfg["protocol"]["current_peak_a"],
            "legacy_208_mask": legacy_mask, "active_physical_electrodes": active}


def diagnostics(system, solution, data, cfg):
    v = data["voltage_complex_v"]
    reciprocal = solution.currents@solution.electrode_potential.T
    reciprocal_error = np.linalg.norm(reciprocal-reciprocal.T)/np.linalg.norm(reciprocal)
    # Rotational symmetry is expected only for equally spaced active electrodes,
    # a homogeneous medium and identical contacts. It is a mesh diagnostic.
    active = data["active_physical_electrodes"]
    n = cfg["geometry"]["electrode_count"]
    gaps = np.diff(np.r_[active, active[0]+n]) % n
    rotational = bool(np.all(gaps == gaps[0]) and np.allclose(system.z, system.z[0])
                      and np.allclose(system.gamma, system.gamma[0], rtol=1e-12, atol=0))
    aligned = np.array([np.roll(row, -i) for i, row in enumerate(v)])
    symmetry_error = float(np.linalg.norm(aligned-aligned.mean(axis=0))/np.linalg.norm(aligned)) if rotational else None
    g = cfg["geometry"]
    analytical_volume = np.pi*(g["diameter_m"]/2)**2*g["height_m"]
    powers = np.real(np.sum(np.conj(solution.electrode_potential)*solution.currents, axis=1))/2
    current_peak = cfg["protocol"]["current_peak_a"]
    diag = {
        "nodes": len(system.mesh.points), "fem_dofs": system.n,
        "fem_order": system.order, "tetrahedra": len(system.mesh.tetrahedra),
        "mesh_volume_m3": float(system.volumes.sum()),
        "volume_relative_error": float(abs(system.volumes.sum()/analytical_volume-1)),
        "electrode_area_m2": system.areas.tolist(),
        "electrode_area_vs_cad_max_relative_error": float(np.max(np.abs(system.areas/system.mesh.cad_areas-1))),
        "linear_residual_relative": solution.residual_relative,
        "electrode_current_max_relative_error": solution.current_error_relative,
        "recovered_net_current_max_a": float(np.max(np.abs(solution.recovered_currents.sum(axis=1)))),
        "reciprocity_relative_error": float(reciprocal_error),
        "rotational_symmetry_relative_error": symmetry_error,
        "real_power_min_w": float(powers.min()),
        "real_power_max_w": float(powers.max()),
        "voltage_peak_max_v": float(np.max(np.abs(v))),
        "current_peak_a": current_peak, "current_rms_a": current_peak/np.sqrt(2),
    }
    # These are algebraic/physical consistency gates, not an accuracy certificate.
    diag["consistency_passed"] = bool(solution.residual_relative < 1e-8
                                      and solution.current_error_relative < 1e-7
                                      and reciprocal_error < 1e-8 and powers.min() > 0)
    return diag
