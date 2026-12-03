"""Independent analytical and conservation tests; no measurement hardware."""
from pathlib import Path
import numpy as np
import pytest
from eit_fem.mesh import Mesh, electrode_centers, generate_mesh
from eit_fem.config import load_config, validate_config
from eit_fem.solver import CEMSystem, protocol_currents, measurement_arrays, parameters, diagnostics

ROOT = Path(__file__).resolve().parents[1]


def cuboid_mesh():
    # Six tetrahedra around body diagonal 0-7. Entire x=0 and x=L faces
    # are electrodes, all other boundaries insulated. This has an exact P1
    # linear potential and R = (L/sigma + z_left + z_right)/cross_section.
    p = np.array([[0,0,0], [1,0,0], [0,1,0], [1,1,0],
                  [0,0,1], [1,0,1], [0,1,1], [1,1,1]], dtype=float)
    p *= [.04, .02, .03]
    t = np.array([[0,1,3,7], [0,3,2,7], [0,2,6,7], [0,6,4,7], [0,4,5,7], [0,5,1,7]])
    electrodes = [np.array([[0,2,6], [0,6,4]]), np.array([[1,3,7], [1,7,5]])]
    return Mesh(p, t, electrodes, np.array([[0,.01,.015], [.04,.01,.015]]), np.full(2,.02*.03))


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("gamma,z", [(.52, np.array([1e-4, 2e-4])),
                                     (.52+0.017j, np.array([1e-4-3e-5j, 2e-4-5e-5j]))])
def test_cem_matches_analytical_cuboid(gamma, z, order):
    mesh = cuboid_mesh()
    solver = CEMSystem(mesh, gamma, z, order=order)
    sol = solver.solve([[-.005, .005]])
    expected = .005*(.04/gamma+z.sum())/(.02*.03)
    actual = sol.electrode_potential[0,1]-sol.electrode_potential[0,0]
    np.testing.assert_allclose(actual, expected, rtol=2e-12)
    # Independent field value including the ground-side contact drop.
    expected_field = .005/(.02*.03)*(mesh.points[:,0]/gamma+z[0])
    np.testing.assert_allclose(sol.node_potential[0], expected_field, rtol=2e-12, atol=1e-13)
    np.testing.assert_allclose(sol.recovered_currents, sol.currents, atol=1e-13)
    assert sol.residual_relative < 1e-12


def test_gauge_invariance_linearity_and_complex_drive():
    mesh = cuboid_mesh()
    a = CEMSystem(mesh, .52, 1e-4, gauge_electrode=0)
    b = CEMSystem(mesh, .52, 1e-4, gauge_electrode=1)
    patterns = np.array([[-.005,.005], [-.01,.01]], dtype=complex)*(1+2j)
    sa, sb = a.solve(patterns), b.solve(patterns)
    da = np.diff(sa.electrode_potential, axis=1)
    db = np.diff(sb.electrode_potential, axis=1)
    np.testing.assert_allclose(da, db, rtol=1e-12)
    np.testing.assert_allclose(da[1], 2*da[0], rtol=1e-12)
    with pytest.raises(ValueError, match="balanced"):
        a.solve([[0,.005]])


def test_protocol_and_geometry_mapping():
    cfg = load_config(ROOT/"configs/reference.json")
    centers = electrode_centers(cfg)
    np.testing.assert_allclose(centers[0], [0,.06,.01], atol=1e-15)
    assert centers[2,0] < 0  # counterclockwise from twelve o'clock
    current = protocol_currents(cfg)
    assert current.shape == (16,32)
    np.testing.assert_allclose(current.sum(axis=1), 0, atol=1e-16)
    assert np.all(current[:,1::2] == 0)
    assert current[0,0] == -cfg['protocol']['current_peak_a'] and current[0,2] == cfg['protocol']['current_peak_a']
    assert current[15,30] == -cfg['protocol']['current_peak_a'] and current[15,0] == cfg['protocol']['current_peak_a']


def test_config_rejects_unknown_keys_and_hidden_complex_values():
    cfg = load_config(ROOT/"configs/reference.json")
    cfg["contact"]["imag_ohm_m2"] = -1e-4
    with pytest.raises(ValueError, match="complex_enabled"):
        validate_config(cfg)
    cfg["physics"]["complex_enabled"] = True
    validate_config(cfg)
    cfg["geometry"]["diameter_mm"] = 120
    with pytest.raises(ValueError, match="Invalid keys"):
        validate_config(cfg)


@pytest.fixture(scope="module")
def cell():
    cfg = load_config(ROOT/"configs/reference.json")
    cfg["mesh"].update(bulk_size_m=.009, electrode_size_m=.0012)
    mesh = generate_mesh(cfg)
    system = CEMSystem(mesh, *parameters(cfg))
    sol = system.solve(protocol_currents(cfg))
    data = measurement_arrays(sol, cfg)
    return cfg, mesh, system, sol, data


def test_cell_boundary_conservation_reciprocity_and_symmetry(cell):
    cfg, mesh, system, sol, data = cell
    # Every contact triangle must belong to exactly one tetrahedral boundary.
    from collections import Counter
    counts = Counter(tuple(sorted(face)) for t in mesh.tetrahedra
                     for face in (t[[0,1,2]],t[[0,1,3]],t[[0,2,3]],t[[1,2,3]]))
    for triangles in mesh.electrodes:
        assert all(counts[tuple(sorted(f))] == 1 for f in triangles)
    diag = diagnostics(system, sol, data, cfg)
    assert diag["consistency_passed"]
    assert diag["rotational_symmetry_relative_error"] < .02
    assert diag["volume_relative_error"] < .015
    assert diag["electrode_area_vs_cad_max_relative_error"] < .08
    np.testing.assert_allclose(sol.recovered_currents[:,1::2], 0, atol=1e-10)
    assert data["ap"].shape == (16,16,2)
    assert data["legacy_208_mask"].sum() == 208
    assert not np.diag(data["phase_valid"]).any()
    np.testing.assert_allclose(data["phase_relative_rad"][data["phase_valid"]], 0, atol=1e-12)
    np.testing.assert_allclose(data["amplitude_source_normalized"][np.arange(16),(np.arange(16)+1)%16], 1)


def test_complex_contact_and_output_reference(cell):
    cfg, mesh, _, _, _ = cell
    cfg = __import__("copy").deepcopy(cfg)
    cfg["physics"]["complex_enabled"] = True
    cfg["contact"]["real_ohm_m2"] = 1e-4
    cfg["contact"]["imag_ohm_m2"] = -1e-4
    system = CEMSystem(mesh, *parameters(cfg))
    sol = system.solve(protocol_currents(cfg))
    data = measurement_arrays(sol, cfg)
    assert diagnostics(system, sol, data, cfg)["consistency_passed"]
    np.testing.assert_allclose(data["phase_relative_rad"][np.arange(16),(np.arange(16)+1)%16], 0, atol=1e-12)
    assert np.max(np.abs(data["phase_relative_rad"])) > .001


def test_mesh_roundtrip_without_pickle(cell, tmp_path):
    _, mesh, _, _, _ = cell
    mesh.save(tmp_path/"mesh.npz")
    loaded = Mesh.load(tmp_path/"mesh.npz")
    np.testing.assert_array_equal(mesh.tetrahedra, loaded.tetrahedra)
    np.testing.assert_array_equal(mesh.points, loaded.points)
    for original, recovered in zip(mesh.electrodes, loaded.electrodes):
        np.testing.assert_array_equal(original, recovered)


def test_output_metadata_ap_and_quadratic_vtk(cell, tmp_path):
    import json
    import xml.etree.ElementTree as ET
    from eit_fem.output import save_results
    cfg, mesh, system, sol, data = cell
    diag = diagnostics(system, sol, data, cfg)
    save_results(tmp_path, cfg, mesh, system, sol, data, diag, 0.)
    metadata = json.loads((tmp_path/"metadata.json").read_text())
    assert metadata["diagnostics"]["fem_dofs"] == system.n
    np.testing.assert_array_equal(np.load(tmp_path/"reference_AP.npy"), data["ap"])
    with np.load(tmp_path/"results.npz", allow_pickle=False) as d:
        assert d["fem_voltage_v"].shape == (16, system.n)
        assert d["fem_element_dofs"].shape == (len(mesh.tetrahedra), 10)
    piece = ET.parse(tmp_path/"field_step_00.vtu").find("./UnstructuredGrid/Piece")
    assert int(piece.attrib["NumberOfPoints"]) == system.n
    types = piece.find("./Cells/DataArray[@Name='types']").text.split()
    assert set(types) == {"24"}
