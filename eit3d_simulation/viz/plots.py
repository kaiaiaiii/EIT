"""
plots.py - result figure and optional VTK export (ParaView).

Figure (2 x 4):
    phantom in 3D | reconstruction in 3D | axial gas-fraction profile | measurement data
    three horizontal slices through the largest bubbles | vertical slice through the axis
Colour: relative conductivity change ds/sigma_water on a diverging map
(blue = lower conductivity = gas, grey = no change, orange = higher conductivity).
For the TSS-ConvNet (voxels=(VoxelGrid, rel)) the slices and the 3D view show the full-resolution
voxel output; the axial profile is computed on the prism grid for all methods (comparable).
"""
import numpy as np

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8c8c8c"


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("gas_div", ["#0e3d7e", "#257de0", "#e6e6e6", "#f47230", "#9a3a0c"])


def _sample(grid, values, pts):
    idx = grid.locate(pts)
    out = np.full(len(pts), np.nan)
    out[idx >= 0] = values[idx[idx >= 0]]
    return out


def _cylinder(ax, R, z0, z1, el):
    a = np.linspace(0, 2 * np.pi, 80)
    for z in (z0, z1):
        ax.plot(R * np.cos(a) * 1e3, R * np.sin(a) * 1e3, z * 1e3, color="0.7", lw=0.8)
    for a0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        ax.plot([R * np.cos(a0) * 1e3] * 2, [R * np.sin(a0) * 1e3] * 2, [z0 * 1e3, z1 * 1e3], color="0.88", lw=0.6)
    p = el.positions() * 1e3
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], c="0.25", s=10, marker="s", depthshade=False)
    ax.set_box_aspect((2 * R, 2 * R, z1 - z0))
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")


def _spheres(ax, bubbles, alpha, wire):
    u, v = np.mgrid[0:2 * np.pi:20j, 0:np.pi:10j]
    for b in bubbles:
        c, r = b.center * 1e3, b.radius * 1e3
        X, Y, Z = c[0] + r * np.cos(u) * np.sin(v), c[1] + r * np.sin(u) * np.sin(v), c[2] + r * np.cos(v)
        if wire:
            ax.plot_wireframe(X, Y, Z, color="0.2", lw=0.4, alpha=alpha)
        else:
            ax.plot_surface(X, Y, Z, color=BLUE, alpha=alpha, linewidth=0)


def plot_results(cfg, el, grid, bubbles, result, true_gas, est_gas, meas, title, out_png, show=False,
                 voxels=None):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    R = cfg.radius
    rel = result.dsigma / cfg.sigma_water
    if voxels is not None:
        vg, vrel = voxels
        sample = lambda pts: vg.sample(vrel, pts)                     # noqa: E731
        cen, crel = vg.centers().reshape(-1, 3), vrel.ravel()
        vmax = max(np.abs(vrel).max(), 1e-12)
    else:
        sample = lambda pts: _sample(grid, rel, pts)                  # noqa: E731
        cen, crel = grid.centroid, rel
        vmax = max(np.abs(rel).max(), 1e-12)
    norm = TwoSlopeNorm(0.0, -vmax, vmax)
    cmap = _cmap()
    z0, z1 = grid.z_edges[0], grid.z_edges[-1]

    fig = plt.figure(figsize=(20, 10))
    fig.suptitle(title, fontsize=13)

    ax = fig.add_subplot(2, 4, 1, projection="3d")
    _cylinder(ax, R, z0, z1, el); _spheres(ax, bubbles, 0.85, wire=False)
    ax.set_title(f"Phantom: {len(bubbles)} gas bubbles in water\n(squares = electrodes)", fontsize=10)

    ax = fig.add_subplot(2, 4, 2, projection="3d")
    _cylinder(ax, R, z0, z1, el); _spheres(ax, bubbles, 0.3, wire=True)
    sel = crel < -0.35 * vmax
    c = cen[sel] * 1e3
    sc = ax.scatter(c[:, 0], c[:, 1], c[:, 2], c=crel[sel], cmap=cmap, norm=norm, s=22 if voxels is None else 6,
                    alpha=0.85, depthshade=False)
    fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.12, label="Δσ / σ_water")
    ax.set_title("Reconstruction: cells with Δσ < −35 % of max\n(wireframe = true bubbles)", fontsize=10)

    from backward.postprocess import layer_profile
    ax = fig.add_subplot(2, 4, 3)
    zc = 0.5 * (grid.z_edges[1:] + grid.z_edges[:-1]) * 1e3
    ax.plot(layer_profile(grid, true_gas) * 100, zc, color=BLUE, lw=2, label="true")
    ax.plot(layer_profile(grid, est_gas) * 100, zc, color=ORANGE, lw=2, label="reconstructed (Maxwell)")
    for r in el.rings:
        ax.axhline(r.z * 1e3, color=GREY, lw=0.8, ls=":")
        ax.text(ax.get_xlim()[1], r.z * 1e3, f" {r.name} ({r.n_electrodes})", va="center", fontsize=8, color="0.35")
    ax.set_xlabel("cross-sectional gas fraction [%]"); ax.set_ylabel("z [mm]")
    ax.set_title("Axial gas-fraction profile", fontsize=10)
    ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)

    ax = fig.add_subplot(2, 4, 4)
    ax.plot(meas.dv * 1e3, lw=0.5, color=GREY, label="with noise")
    ax.plot((meas.v_obj_clean - meas.v_ref_clean) * 1e3, lw=0.8, color=BLUE, label="noise-free")
    ax.set_xlabel("measurement index (channel × electrode)"); ax.set_ylabel("ΔV [mV]")
    ax.set_title(f"Difference data ({len(meas.dv)} values, noise σ = {meas.noise_std*1e6:.1f} µV)", fontsize=10)
    ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)

    # horizontal slices through the three largest bubbles (or the ring planes)
    big = sorted(bubbles, key=lambda b: -b.radius)[:3]
    zs = sorted(b.center[2] for b in big) if len(big) == 3 else [r.z for r in el.rings]
    zs = sorted(zs)
    n = 121
    g = np.linspace(-R, R, n)
    X, Y = np.meshgrid(g, g)
    a = np.linspace(0, 2 * np.pi, 100)
    for i, z in enumerate(zs):
        ax = fig.add_subplot(2, 4, 5 + i)
        pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])
        img = sample(pts).reshape(n, n)
        img[np.hypot(X, Y) > R] = np.nan
        im = ax.imshow(img, origin="lower", extent=(-R * 1e3, R * 1e3, -R * 1e3, R * 1e3), cmap=cmap, norm=norm)
        ax.plot(R * np.cos(a) * 1e3, R * np.sin(a) * 1e3, "k", lw=1)
        for b in bubbles:
            dz = z - b.center[2]
            if abs(dz) < b.radius:
                rr = np.sqrt(b.radius ** 2 - dz ** 2)
                ax.plot((b.center[0] + rr * np.cos(a)) * 1e3, (b.center[1] + rr * np.sin(a)) * 1e3, "k--", lw=1)
        ax.set_title(f"Slice z = {z*1e3:+.1f} mm (-- true bubble)", fontsize=10)
        ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    slice_axes = fig.axes[-3:]

    # vertical slice through the axis and the largest bubble
    ax = fig.add_subplot(2, 4, 8)
    phi = np.arctan2(big[0].center[1], big[0].center[0]) if big else 0.0
    s = np.linspace(-R, R, 81)
    zz = np.linspace(z0, z1, 161)
    S, Z = np.meshgrid(s, zz)
    pts = np.column_stack([S.ravel() * np.cos(phi), S.ravel() * np.sin(phi), Z.ravel()])
    img = sample(pts).reshape(S.shape)
    ax.imshow(img, origin="lower", extent=(-R * 1e3, R * 1e3, z0 * 1e3, z1 * 1e3), cmap=cmap, norm=norm, aspect="equal")
    d = np.array([np.cos(phi), np.sin(phi), 0.0])
    for b in bubbles:
        off = np.linalg.norm(np.cross(b.center * [1, 1, 0], d))          # distance from the plane
        if off < b.radius:
            rr = np.sqrt(b.radius ** 2 - off ** 2)
            sc_ = b.center[:2] @ d[:2]
            ax.plot((sc_ + rr * np.cos(a)) * 1e3, (b.center[2] + rr * np.sin(a)) * 1e3, "k--", lw=1)
    for r in el.rings:
        ax.plot([-R * 1e3, R * 1e3], [r.z * 1e3] * 2, ls="none", marker="s", color="0.25", ms=5)
    ax.set_title(f"Vertical slice at φ = {np.degrees(phi):.0f}°", fontsize=10)
    ax.set_xlabel("s [mm]"); ax.set_ylabel("z [mm]")

    fig.subplots_adjust(left=0.04, right=0.95, top=0.9, bottom=0.06, wspace=0.35, hspace=0.3)
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.012, pos.y0, 0.008, pos.height])
    fig.colorbar(im, cax=cax, label="Δσ / σ_water (slices)")
    fig.savefig(out_png, dpi=130)
    if show:
        plt.show()
    plt.close(fig)


def export_vtk(path, mesh, cell_data):
    """Write an unstructured tetra grid with cell data (requires pyvista)."""
    import pyvista as pv
    cells = np.hstack([np.full((mesh.n_elem, 1), 4), mesh.tets]).ravel()
    ug = pv.UnstructuredGrid(cells, np.full(mesh.n_elem, pv.CellType.TETRA), mesh.nodes)
    for k, v in cell_data.items():
        ug.cell_data[k] = v
    ug.save(path)
