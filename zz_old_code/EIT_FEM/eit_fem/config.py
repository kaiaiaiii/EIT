"""Explicit, validated input; reject unknown keys to catch config typos."""
from copy import deepcopy
import json
import math
from pathlib import Path


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    keys = {
        "geometry": {"diameter_m", "height_m", "electrode_count", "electrode_diameter_m",
                     "electrode_center_z_m", "electrode_zero_angle_deg", "numbering"},
        "protocol": {"active_physical_electrodes", "current_peak_a", "frequency_hz"},
        "medium": {"conductivity_s_per_m", "relative_permittivity"},
        "contact": {"real_ohm_m2", "imag_ohm_m2"},
        "physics": {"complex_enabled", "fem_order"},
        "mesh": {"bulk_size_m", "electrode_size_m", "electrode_edge_size_m", "refine_distance_m"},
    }
    if not set(keys) <= set(cfg) or set(cfg)-set(keys)-{"phantoms", "images", "sampling"}:
        raise ValueError(f"Config sections must be {sorted(keys)}")
    for section, required in keys.items():
        actual = set(cfg[section])
        if not required <= actual or actual - required - ({"note", "phantom_size_m", "phantom_refine_distance_m"} if section == "mesh" else {"note"}):
            raise ValueError(f"Invalid keys in {section}; required: {sorted(required)}; optional: note")

    def positive(value, name, allow_zero=False):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if value < 0 or (value == 0 and not allow_zero):
            raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")

    g, p, m = cfg["geometry"], cfg["protocol"], cfg["mesh"]
    for k in ("diameter_m", "height_m", "electrode_diameter_m", "electrode_center_z_m"):
        positive(g[k], k)
    n = g["electrode_count"]
    if type(n) is not int or n < 4:
        raise ValueError("electrode_count must be an integer >= 4")
    if not math.isfinite(g["electrode_zero_angle_deg"]):
        raise ValueError("electrode_zero_angle_deg must be finite")
    if g["numbering"] not in ("clockwise", "counterclockwise"):
        raise ValueError("numbering must be clockwise or counterclockwise")
    a = g["electrode_diameter_m"] / 2
    r = g["diameter_m"] / 2
    z = g["electrode_center_z_m"]
    if not (a < z < g["height_m"] - a):
        raise ValueError("Electrodes must lie entirely between bottom and liquid surface")
    if 2*a >= 2*r*math.sin(math.pi/n):
        raise ValueError("Electrode footprints overlap")
    active = p["active_physical_electrodes"]
    if not isinstance(active, list) or len(active) < 3 or len(set(active)) != len(active):
        raise ValueError("active_physical_electrodes must contain >= 3 unique indices")
    if any(type(i) is not int or i < 0 or i >= n for i in active):
        raise ValueError("Active electrode index outside geometry")
    positive(p["current_peak_a"], "current_peak_a")
    positive(p["frequency_hz"], "frequency_hz")
    positive(cfg["medium"]["conductivity_s_per_m"], "conductivity_s_per_m")
    positive(cfg["medium"]["relative_permittivity"], "relative_permittivity", True)
    if type(cfg["physics"]["complex_enabled"]) is not bool:
        raise ValueError("complex_enabled must be true or false")
    if type(cfg["physics"]["fem_order"]) is not int or cfg["physics"]["fem_order"] not in (1, 2):
        raise ValueError("fem_order must be 1 or 2")
    for key in ("real_ohm_m2", "imag_ohm_m2"):
        value = cfg["contact"][key]
        values = value if isinstance(value, list) else [value]
        if isinstance(value, list) and len(value) != n:
            raise ValueError(f"{key}: use one value or a list of {n} physical-electrode values")
        for v in values:
            if key == "real_ohm_m2":
                positive(v, key)
            elif not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                raise ValueError(f"{key} must be finite")
        if key == "imag_ohm_m2" and not cfg["physics"]["complex_enabled"] and any(v != 0 for v in values):
            raise ValueError("Nonzero imaginary contact impedance requires complex_enabled=true")
    for k in m:
        if k != "note":
            positive(m[k], k)
    if m["electrode_size_m"] > a or m["bulk_size_m"] < m["electrode_size_m"]:
        raise ValueError("Need electrode_size_m <= electrode radius and <= bulk_size_m")
    if m["electrode_edge_size_m"] > m["electrode_size_m"]:
        raise ValueError("electrode_edge_size_m must be <= electrode_size_m")

    from .phantoms import validate_phantoms
    validate_phantoms(cfg)

def scaled_mesh_config(cfg, scale):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Mesh scale must be positive and finite")
    new = deepcopy(cfg)
    for key in ("bulk_size_m", "electrode_size_m", "electrode_edge_size_m"):
        new["mesh"][key] *= scale
    if "phantom_size_m" in new["mesh"]:
        new["mesh"]["phantom_size_m"] *= scale
    validate_config(new)
    return new
