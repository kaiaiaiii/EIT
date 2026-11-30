"""
config.py - all physical and numerical parameters in one place (SI units internally).

Coordinate system (same as the real sensor / nico's eit3d package):
    origin in the centre of the middle electrode ring, z along the pipe axis (upwards),
    pipe from z = -length/2 to +length/2.
Electrode numbering:
    middle ring  0 ... 31   (32 electrodes, z = 0)
    top ring    32 ... 47   (16 electrodes, z = +ring_spacing)
    bottom ring 48 ... 63   (16 electrodes, z = -ring_spacing)
Electrode 0, 32 and 48 sit on the +x axis, numbering runs counter-clockwise seen from above.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class RingSpec:
    name: str
    z: float                    # axial position of the ring centre [m]
    n_electrodes: int
    angle_offset: float = 0.0   # angle of the first electrode [rad]
    drive: bool = True          # may this ring inject current?


@dataclass
class SensorConfig:
    diameter: float = 0.124         # inner pipe diameter [m]  (user input)
    length: float = 0.31            # simulated pipe section [m]; ends are treated as insulating
    ring_spacing: float = 0.062     # axial distance middle ring <-> top/bottom ring [m]
    n_middle: int = 32
    n_outer: int = 16
    el_width: float = 0.006         # electrode width along the circumference [m] (assumed, adjust!)
    el_height: float = 0.010        # electrode height along z [m] (assumed, adjust!)
    drive_rings: tuple = ("mid", "top", "bottom")

    sigma_water: float = 0.05       # tap water ~500 uS/cm [S/m]
    sigma_gas: float = 1e-5         # air bubble, practically insulating [S/m]
    z_contact: float = 5e-3         # contact impedance [Ohm m^2]
    current: float = 1e-3           # excitation current amplitude [A]

    @property
    def radius(self):
        return 0.5 * self.diameter

    @property
    def rings(self):
        return [RingSpec("mid", 0.0, self.n_middle, drive="mid" in self.drive_rings),
                RingSpec("top", +self.ring_spacing, self.n_outer, drive="top" in self.drive_rings),
                RingSpec("bottom", -self.ring_spacing, self.n_outer, drive="bottom" in self.drive_rings)]

    def validate(self):
        R = self.radius
        for ring in self.rings:
            pitch = 2 * np.pi * R / ring.n_electrodes
            if self.el_width >= 0.9 * pitch:
                raise ValueError(f"electrode width {self.el_width*1e3:.1f} mm too large for ring '{ring.name}' "
                                 f"(pitch {pitch*1e3:.1f} mm) - reduce --el-width or increase --diameter")
        top = self.ring_spacing + self.el_height / 2
        if top >= self.length / 2 - 0.01:
            raise ValueError("pipe section too short for the outer rings - increase --length")


@dataclass
class MeshSpec:
    """Resolution of the structured (extruded) tetrahedral mesh."""
    n_radial: int = 10          # number of concentric node rings in the cross-section
    radial_grading: float = 0.8  # r_k = R (k/n)^g, g < 1 refines towards the wall (high sensitivity)
    el_seg: int = 2             # boundary segments across one electrode width
    max_arc: float = 0.004      # max. boundary segment length in the gaps [m]
    dz_el: float = 0.0025       # axial step on electrodes [m]
    dz_near: float = 0.005      # axial step between / close to the rings [m]
    dz_far: float = 0.02        # axial step towards the pipe ends [m]
    near_band: float = 0.025    # band beyond the outer rings that is still meshed with dz_near [m]


# Forward (data generating) mesh is finer than the inverse mesh to avoid the "inverse crime".
MESH_PRESETS = {
    "fine": MeshSpec(n_radial=12, el_seg=3, max_arc=0.003, dz_el=0.002, dz_near=0.004, dz_far=0.015),   # ~100k nodes
    "forward": MeshSpec(n_radial=10, el_seg=3, max_arc=0.004, dz_el=0.0025, dz_near=0.005, dz_far=0.02),  # ~55k nodes
    "inverse": MeshSpec(n_radial=8, el_seg=2, max_arc=0.006, dz_el=0.005, dz_near=0.0075, dz_far=0.025),  # ~20k nodes
    "fast": MeshSpec(n_radial=6, el_seg=1, max_arc=0.008, dz_el=0.005, dz_near=0.008, dz_far=0.03),       # ~11k nodes
}


@dataclass
class GridSpec:
    """Reconstruction parameters: coarse prisms (cross-section triangle x axial layer)."""
    n_radial: int = 5
    n_boundary: int = 32
    dz: float = 0.0125          # layer thickness [m]
    z_margin: float = 0.03      # region of interest extends this far beyond the outer rings [m]
