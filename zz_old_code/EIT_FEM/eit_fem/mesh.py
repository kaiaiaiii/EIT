"""CAD-conforming linear tetrahedra, with finite circular electrode patches.

Patch boundary: intersection of the cylinder wall with a sphere of radius d/2
centred on the wall. Spheres are CAD tools only, NOT physical volumes. This
approximates a circular pad on an unrolled flexible PCB (see README).
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class Mesh:
    points: np.ndarray                  # (nodes, 3), metres
    tetrahedra: np.ndarray              # (elements, 4), zero-based
    electrodes: list[np.ndarray]        # each (triangles, 3), physical index
    centers: np.ndarray                 # (physical electrodes, 3)
    cad_areas: np.ndarray               # actual CAD areas, m2

    material_ids: np.ndarray | None = None  # 0 electrolyte, 1..N CAD phantom volumes

    def save(self, path):
        counts = np.array([len(x) for x in self.electrodes], dtype=np.int64)
        np.savez_compressed(path, points=self.points, tetrahedra=self.tetrahedra,
                            electrode_triangles=np.concatenate(self.electrodes),
                            electrode_counts=counts, centers=self.centers, cad_areas=self.cad_areas,
                            material_ids=self.material_ids if self.material_ids is not None else np.zeros(len(self.tetrahedra), dtype=np.int32))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            electrodes = np.split(d["electrode_triangles"], np.cumsum(d["electrode_counts"])[:-1])
            return cls(d["points"], d["tetrahedra"], electrodes, d["centers"], d["cad_areas"],
                       d["material_ids"] if "material_ids" in d else np.zeros(len(d["tetrahedra"]), dtype=np.int32))


def electrode_centers(cfg):
    g = cfg["geometry"]
    sign = 1 if g["numbering"] == "counterclockwise" else -1
    angle = np.deg2rad(g["electrode_zero_angle_deg"]) + sign*2*np.pi*np.arange(g["electrode_count"])/g["electrode_count"]
    r = g["diameter_m"]/2
    return np.column_stack((r*np.cos(angle), r*np.sin(angle),
                            np.full(len(angle), g["electrode_center_z_m"])))


def generate_mesh(cfg, msh_path=None, verbose=False):
    try:
        import gmsh
    except (ImportError, OSError) as exc:
        raise RuntimeError("Gmsh could not load. See README installation, including Linux libglu1-mesa/libxft2.") from exc
    if gmsh.isInitialized():
        raise RuntimeError("generate_mesh owns its Gmsh session; close any existing Gmsh session first")
    gmsh.initialize()
    try:
        gmsh.model.add("EIT_32_16")
        gmsh.option.setNumber("General.Terminal", int(verbose))
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.RandomSeed", 1)
        occ = gmsh.model.occ
        g, m = cfg["geometry"], cfg["mesh"]
        r, a = g["diameter_m"]/2, g["electrode_diameter_m"]/2
        centers = electrode_centers(cfg)
        cylinder = occ.addCylinder(0, 0, 0, 0, 0, g["height_m"], r)
        spheres = [(3, occ.addSphere(*center, a)) for center in centers]
        _, mapping = occ.fragment([(3, cylinder)], spheres)
        inside = mapping[0]
        occ.remove([v for v in occ.getEntities(3) if v not in inside], recursive=True)
        occ.synchronize()
        outer = gmsh.model.getBoundary(inside, combined=True, oriented=False)
        # Rebuild the volume from its outside shell: remove all artificial inner
        # sphere interfaces, while retaining the split contact patches on the wall.
        shell = occ.addSurfaceLoop([tag for _, tag in outer])
        volume = occ.addVolume([shell])
        occ.remove(inside, recursive=False)
        occ.remove([s for s in occ.getEntities(2) if s not in outer], recursive=True)
        occ.synchronize()
        from .phantoms import validate_phantoms
        phantom_cfg, _, _ = validate_phantoms(cfg)
        objects = phantom_cfg['objects']
        regions = {0: [volume]}
        if objects:
            tools = [(3, occ.addCylinder(*o['center_m'], 0, 0, 0, g['height_m'], o['diameter_m']/2)) for o in objects]
            _, parts = occ.fragment([(3, volume)], tools)
            all_volumes = {tag for dim, tag in parts[0] if dim == 3}
            regions = {i+1: [tag for dim, tag in group if dim == 3 and tag in all_volumes]
                       for i, group in enumerate(parts[1:])}
            solid = {tag for tags in regions.values() for tag in tags}
            regions[0] = sorted(all_volumes-solid)
            if any(not tags for tags in regions.values()) or sum(map(len, regions.values())) != len(all_volumes):
                raise RuntimeError('Phantom CAD fragmentation produced missing or overlapping regions')
            occ.synchronize()
        else:
            all_volumes = {volume}
        boundary = gmsh.model.getBoundary([(3, t) for t in sorted(all_volumes)], combined=True, oriented=False)
        outer_tags = {tag for _, tag in boundary}
        interfaces = set()
        for material, tags_ in regions.items():
            if material:
                interfaces.update(tag for _, tag in gmsh.model.getBoundary([(3, t) for t in tags_], combined=True, oriented=False)
                                  if tag not in outer_tags)
        faces = [[] for _ in centers]
        cad_areas = np.zeros(len(centers))
        for dim, tag in boundary:
            area = occ.getMass(dim, tag)
            # A patch crossing the cylinder's CAD seam consists of two faces.
            if gmsh.model.getType(dim, tag) == "Cylinder" and area < 1.1*np.pi*a*a:
                center = np.array(occ.getCenterOfMass(dim, tag))
                index = int(np.argmin(np.linalg.norm(centers-center, axis=1)))
                if np.linalg.norm(center-centers[index]) > a:
                    raise RuntimeError("Unable to assign electrode CAD face")
                faces[index].append(tag)
                cad_areas[index] += area
        if any(not f for f in faces) or not np.allclose(cad_areas, np.pi*a*a, rtol=0.01):
            raise RuntimeError("Missing or incorrectly sized electrode surfaces")
        for material, tags_ in regions.items():
            gmsh.model.addPhysicalGroup(3, tags_, material+1, 'electrolyte' if material == 0 else f'phantom_{material:02d}')
        if interfaces:
            gmsh.model.addPhysicalGroup(2, sorted(interfaces), 50, 'phantom_interfaces')
        for i, group in enumerate(faces):
            gmsh.model.addPhysicalGroup(2, group, 100+i, f"electrode_{i:02d}")
        electrode_faces = {t for group in faces for t in group}
        insulating = [t for _, t in boundary if t not in electrode_faces]
        gmsh.model.addPhysicalGroup(2, insulating, 2, "insulating_wall_bottom_surface")
        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(distance, "FacesList", sorted(electrode_faces))
        gmsh.model.mesh.field.setNumber(distance, "Sampling", 60)
        threshold = gmsh.model.mesh.field.add("Threshold")
        for key, value in {"InField": distance, "SizeMin": m["electrode_size_m"],
                           "SizeMax": m["bulk_size_m"], "DistMin": a/2,
                           "DistMax": m["refine_distance_m"]}.items():
            gmsh.model.mesh.field.setNumber(threshold, key, value)
        # CEM contact edges have steep gradients. Refine their true external
        # rims separately; do not include an artificial CAD seam inside a pad.
        rims = sorted({tag for group in faces
                       for _, tag in gmsh.model.getBoundary([(2, t) for t in group],
                                                           combined=True, oriented=False)})
        edge_distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(edge_distance, "CurvesList", rims)
        gmsh.model.mesh.field.setNumber(edge_distance, "Sampling", 120)
        edge_threshold = gmsh.model.mesh.field.add("Threshold")
        for key, value in {"InField": edge_distance, "SizeMin": m["electrode_edge_size_m"],
                           "SizeMax": m["electrode_size_m"], "DistMin": m["electrode_edge_size_m"],
                           "DistMax": a/2, "StopAtDistMax": 1}.items():
            gmsh.model.mesh.field.setNumber(edge_threshold, key, value)
        minimum = gmsh.model.mesh.field.add("Min")
        fields = [threshold, edge_threshold]
        if interfaces:
            phantom_distance = gmsh.model.mesh.field.add('Distance')
            gmsh.model.mesh.field.setNumbers(phantom_distance, 'FacesList', sorted(interfaces))
            gmsh.model.mesh.field.setNumber(phantom_distance, 'Sampling', 80)
            phantom_threshold = gmsh.model.mesh.field.add('Threshold')
            for key, value in {'InField': phantom_distance, 'SizeMin': m.get('phantom_size_m', .002),
                               'SizeMax': m['bulk_size_m'], 'DistMin': 0,
                               'DistMax': m.get('phantom_refine_distance_m', .006)}.items():
                gmsh.model.mesh.field.setNumber(phantom_threshold, key, value)
            fields.append(phantom_threshold)
        gmsh.model.mesh.field.setNumbers(minimum, "FieldsList", fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(minimum)
        for key, value in {"Mesh.MeshSizeFromPoints": 0, "Mesh.MeshSizeFromCurvature": 0,
                           "Mesh.MeshSizeExtendFromBoundary": 0, "Mesh.Algorithm3D": 1,
                           "Mesh.ElementOrder": 1, "Mesh.Optimize": 1}.items():
            gmsh.option.setNumber(key, value)
        gmsh.model.mesh.generate(3)
        if msh_path is not None:
            gmsh.write(str(Path(msh_path)))
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        tags = np.asarray(tags)
        coords = np.asarray(xyz).reshape(-1, 3)
        tetra_parts, material_parts = [], []
        for material, volume_tags in sorted(regions.items()):
            for volume_tag in volume_tags:
                elements = gmsh.model.mesh.getElementsByType(4, volume_tag)[1].reshape(-1, 4)
                tetra_parts.append(elements)
                material_parts.append(np.full(len(elements), material, dtype=np.int32))
        tet_tags = np.concatenate(tetra_parts)
        material_ids = np.concatenate(material_parts)
        tri_tags = [np.concatenate([gmsh.model.mesh.getElementsByType(2, t)[1].reshape(-1, 3)
                                    for t in group]) for group in faces]
        # Discard orphan CAD nodes; scipy must not receive zero matrix rows.
        used = np.unique(tet_tags)
        order = np.argsort(tags)
        points = coords[order[np.searchsorted(tags[order], used)]]
        tetrahedra = np.searchsorted(used, tet_tags).astype(np.int32)
        electrodes = []
        for tri in tri_tags:
            if not np.isin(tri, used).all():
                raise RuntimeError("Electrode surface has nodes absent from the volume mesh")
            electrodes.append(np.searchsorted(used, tri).astype(np.int32))
        return Mesh(points, tetrahedra, electrodes, centers, cad_areas, material_ids)
    finally:
        gmsh.finalize()
