"""Portable numerical results, figures and a ParaView-compatible field file."""
import csv
import json
from pathlib import Path
import platform
import numpy as np


def json_write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def write_vtu(path, system, field):
    """ASCII VTK XML, including P2 edge degrees of freedom (VTK quadratic tetra)."""
    def array(name, values, kind="Float64", components=1):
        text = " ".join(map(str, np.asarray(values).ravel()))
        return f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{components}" format="ascii">{text}</DataArray>'
    count = len(system.mesh.tetrahedra)
    connectivity = system.basis.element_dofs.T
    points = system.basis.doflocs.T
    nodes_per_cell = connectivity.shape[1]
    vtk_type = 10 if system.order == 1 else 24
    gamma = system.gamma
    text = ['<?xml version="1.0"?>', '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
            f'<UnstructuredGrid><Piece NumberOfPoints="{len(points)}" NumberOfCells="{count}">',
            '<PointData Scalars="potential_real_v">', array("potential_real_v", field.real),
            array("potential_imag_v", field.imag), array("potential_peak_v", np.abs(field)), '</PointData>',
            '<CellData>', array("admittivity_real_s_per_m", np.real(gamma)),
            array("admittivity_imag_s_per_m", np.imag(gamma)), '</CellData>',
            '<Points>', array("points", points, components=3), '</Points><Cells>',
            array("connectivity", connectivity, "Int32"),
            array("offsets", np.arange(1, count+1)*nodes_per_cell, "Int32"),
            array("types", np.full(count, vtk_type), "UInt8"), '</Cells></Piece></UnstructuredGrid></VTKFile>']
    Path(path).write_text("\n".join(text), encoding="utf-8")


def save_results(folder, cfg, mesh, system, solution, data, diag, elapsed):
    import scipy
    import gmsh
    import skfem
    from . import __version__
    folder = Path(folder)
    json_write(folder/"config_used.json", cfg)
    ground_values = solution.electrode_potential[np.arange(len(solution.currents)), data["active_physical_electrodes"]]
    relative_field = solution.node_potential-ground_values[:, None]
    relative_dofs = solution.dof_potential-ground_values[:, None]
    np.savez_compressed(folder/"results.npz", **data, node_voltage_v=relative_field,
                        fem_voltage_v=relative_dofs, fem_dof_coordinates_m=system.basis.doflocs.T,
                        fem_element_dofs=system.basis.element_dofs.T,
                        currents_a=solution.currents, recovered_currents_a=solution.recovered_currents)
    np.save(folder/"reference_AP.npy", data["ap"])
    mesh.save(folder/"mesh.npz")
    for name, key in (("amplitude_peak_v.csv", "amplitude_peak_v"), ("phase_relative_rad.csv", "phase_relative_rad")):
        np.savetxt(folder/name, data[key], delimiter=",", header="rows: ground channel; columns: voltage channel", comments="# ")
    with (folder/"electrodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["physical_electrode", "measurement_channel", "x_m", "y_m", "z_m", "mesh_area_m2", "contact_real_ohm_m2", "contact_imag_ohm_m2"])
        active = list(data["active_physical_electrodes"])
        for k, center in enumerate(mesh.centers):
            writer.writerow([k, active.index(k) if k in active else "", *center, system.areas[k], system.z[k].real, system.z[k].imag])
    metadata = {"software_version": __version__, "python": platform.python_version(),
                "numpy": np.__version__, "scipy": scipy.__version__, "gmsh": gmsh.__version__, "scikit_fem": skfem.__version__,
                "elapsed_s": elapsed, "units": "SI; voltage amplitudes and currents are PEAK, not RMS",
                "phasor_convention": "Re(U exp(+i omega t)); source current phasor is real positive",
                "phase_reference": "injection electrode voltage, separately in every experiment",
                "zero_voltage_phase": "0 placeholder; use results.npz phase_valid mask",
                "electrode_geometry": "cylinder wall intersected by spheres; spheres removed after CAD imprint",
                "assumptions": ["contact: "+cfg['contact'].get('note', 'specified in config'),
                                "medium: "+cfg['medium'].get('note', 'specified in config'),
                                "ideal current source, ideal wires and switches", "infinite measurement input impedance",
                                "insulating bottom, exposed wall and free liquid surface", "homogeneous electrolyte, no phantom"],
                "diagnostics": diag}
    json_write(folder/"metadata.json", metadata)
    write_vtu(folder/"field_step_00.vtu", system, relative_dofs[0])
    plot_results(folder, cfg, mesh, data, relative_field[0], system, relative_dofs[0])


def plot_results(folder, cfg, mesh, data, field, system, field_dofs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Circle
    m = len(data["active_physical_electrodes"])
    ticks = np.arange(0, m, 4)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, plane, title in zip(axes, (data["amplitude_peak_v"],
                                      np.ma.masked_where(~data["phase_valid"], data["phase_relative_rad"])),
                                ("Amplitude / V (peak)", "Phase relative to source / rad")):
        im = ax.imshow(plane, interpolation="nearest")
        ax.set(xlabel="Voltage channel", ylabel="Ground channel", title=title, xticks=ticks, yticks=ticks)
        fig.colorbar(im, ax=ax)
    fig.savefig(folder/"amplitude_phase.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
    r = cfg["geometry"]["diameter_m"]*500
    ax.add_patch(Circle((0, 0), r, fill=False, color="gray"))
    centers = mesh.centers*1000
    active = set(data["active_physical_electrodes"])
    for k, point in enumerate(centers):
        color = "C0" if k in active else "0.65"
        ax.plot(point[0], point[1], "o", color=color)
        ax.text(point[0]*1.10, point[1]*1.10, str(k), ha="center", va="center", fontsize=8, color=color)
    ax.set(xlim=(-1.22*r, 1.22*r), ylim=(-1.22*r, 1.22*r), aspect="equal",
           xlabel="x / mm", ylabel="y / mm", title="Physical electrodes: blue = measured, gray = floating")
    fig.savefig(folder/"electrode_mapping.png", dpi=160)
    plt.close(fig)
    # Intersect actual tetrahedra with the middle plane (no new Delaunay mesh).
    # Color is the mean of the P1/P2 potential at intersection vertices.
    z = cfg["geometry"]["height_m"]/2
    coords = mesh.points[mesh.tetrahedra]
    selected = np.where((coords[:, :, 2].min(axis=1) <= z) & (coords[:, :, 2].max(axis=1) >= z))[0]
    polygons, colors = [], []
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    p2_edges = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}
    for t in selected:
        p, val = coords[t], field[mesh.tetrahedra[t]].real
        intersections, samples = [], []
        for i, j in edges:
            if p[i, 2] == p[j, 2]:
                continue
            fraction = (z-p[i, 2])/(p[j, 2]-p[i, 2])
            if 0 <= fraction <= 1:
                intersections.append(p[i, :2]+fraction*(p[j, :2]-p[i, :2]))
                if system.order == 1:
                    samples.append(val[i]+fraction*(val[j]-val[i]))
                else:
                    mid = field_dofs[system.basis.element_dofs[p2_edges[(i, j)], t]].real
                    left, right = 1-fraction, fraction
                    samples.append(left*(2*left-1)*val[i]+right*(2*right-1)*val[j]+4*left*right*mid)
        if len(intersections) < 3:
            continue
        points, unique = np.unique(np.round(intersections, decimals=13), axis=0, return_index=True)
        if len(points) < 3:
            continue
        center = points.mean(axis=0)
        order = np.argsort(np.arctan2(points[:, 1]-center[1], points[:, 0]-center[0]))
        polygons.append(points[order]*1000)
        colors.append(np.asarray(samples)[unique].mean())
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    collection = PolyCollection(polygons, array=np.array(colors), edgecolors="face", linewidths=0.15, cmap="viridis")
    ax.add_collection(collection)
    ax.set(xlim=(-r, r), ylim=(-r, r), aspect="equal", xlabel="x / mm", ylabel="y / mm",
           title=f"Re(potential), z = {z*1000:g} mm; ground channel 0")
    fig.colorbar(collection, ax=ax, label="V, relative to return electrode")
    fig.savefig(folder/"potential_midplane.png", dpi=160)
    plt.close(fig)
