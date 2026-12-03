"""Usage: python examples/read_results.py results/reference"""
from pathlib import Path
import sys
import numpy as np

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/reference")
with np.load(folder/"results.npz", allow_pickle=False) as d:
    print("Amplitude shape:", d["amplitude_peak_v"].shape)
    print("Peak voltage range / V:", d["amplitude_peak_v"].min(), d["amplitude_peak_v"].max())
    print("Measured physical electrodes:", d["active_physical_electrodes"])
    print("Source voltages / V:", d["voltage_complex_v"][np.arange(16), (np.arange(16)+1)%16])
    print("Ground phases are undefined; use phase_valid when evaluating phase.")
