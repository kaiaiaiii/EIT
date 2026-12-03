# eit3d_simulation — 3D EIT of a water pipe with gas bubbles

FEM forward simulation, classical reconstruction (one-step / Gauss–Newton), **3D excitation
patterns**, and a learned reconstruction with a **3D TSS-ConvNet**. Everything is plain
NumPy/SciPy, and the network uses PyTorch.

This document explains *what* happens in the code, *what* is implemented, and *why* it was done
that way. It is long on purpose. Each section stands on its own, so jump to the part you need.

---

## Contents

1. [Quick start](#1-quick-start)
2. [The pipeline at a glance](#2-the-pipeline-at-a-glance)
3. [Directory layout](#3-directory-layout)
4. [Sensor, coordinates and units](#4-sensor-coordinates-and-units)
5. [Physics: the Complete Electrode Model](#5-physics-the-complete-electrode-model)
6. [Mesh](#6-mesh)
7. [FEM solver](#7-fem-solver)
8. [Excitation and measurement protocols (incl. 3D patterns)](#8-excitation-and-measurement-protocols)
9. [Forward simulation: phantoms and noise](#9-forward-simulation-phantoms-and-noise)
10. [Classical reconstruction](#10-classical-reconstruction)
11. [Learned reconstruction: the 3D TSS-ConvNet](#11-learned-reconstruction-the-3d-tss-convnet)
12. [Command-line reference](#12-command-line-reference)
13. [Output files](#13-output-files)
14. [What has been verified](#14-what-has-been-verified)
15. [Limitations and next steps](#15-limitations-and-next-steps)
16. [References](#16-references)

---

## 1. Quick start

```bash
pip install -r requirements.txt          # numpy, scipy, matplotlib (+ torch for the network)
                                         # the venv ../rekon/.venv already has all of them

# classical reconstruction, hardware pattern vs. 3D pattern
python run_eit3d.py --pattern 64N   --method gn
python run_eit3d.py --pattern 64N3D --method gn

# how much do the 3D patterns help? (Jacobian analysis, ~10 min)
python analyze_patterns.py

# learned reconstruction: data -> training -> use
python make_dataset.py --pattern 64N3D --n 10000 --mesh inverse --out data/64N3D/train
python make_dataset.py --pattern 64N3D --n 500   --mesh inverse --out data/64N3D/val  --seed 1
python make_dataset.py --pattern 64N3D --n 300   --mesh forward --out data/64N3D/test --seed 2
python train_tss.py --data data/64N3D/train --val data/64N3D/val --out runs/tss_64N3D
python run_eit3d.py --pattern 64N3D --method tss --checkpoint runs/tss_64N3D/best.pt

# consistency tests
python tests/test_patterns_learned.py
```

Run every script from this directory (`eit3d_simulation/`), because imports are relative to it.

---

## 2. The pipeline at a glance

```
                       core/config.py  SensorConfig (diameter, rings, electrodes, σ, z_c, I)
                                │
            core/electrodes.py  ▼  electrode angles / heights / rings
                                │
              core/patterns.py  ▼  Protocol: currents I (L×nE), measurements M (L×nM), mask
                                │            ← 2D in-ring pairs, 3D cross-ring pairs, trig patterns
                 ┌──────────────┴───────────────────────┐
                 ▼                                      ▼
     FORWARD (data generation)               INVERSE (reconstruction)
  core/mesh.py  fine mesh "forward"        ┌───────────────────────────┬─────────────────────────┐
  forward/phantom.py  bubbles → σ_e        │ classical  backward/      │ learned  learned/       │
  core/fem.py   CEM solve                  │ coarse mesh "inverse"     │ TSS-ConvNet             │
  forward/simulate.py  + noise             │ prism parameters          │ dV matrix → voxel gas   │
        │                                  │ adjoint Jacobian          │ fraction 32×32×32       │
        │   v_ref, v_obj (masked vectors)  │ one-step / Gauss-Newton   │ trained on simulated    │
        └─────────────────────────────────►│ Maxwell σ → gas fraction  │ data (make_dataset.py,  │
                                           │                           │ train_tss.py)           │
                                           └─────────────┬─────────────┴────────────┬────────────┘
                                                         ▼                          ▼
                                    backward/postprocess.py: gas fraction, metrics, localisation
                                    viz/plots.py: figure;  optional VTK
```

The forward and the classical inverse problem use **different meshes** (fine `forward` versus coarser
`inverse`). If the same mesh generated the data and inverted it, modelling errors would cancel and
results would look too good (the "inverse crime"). For the same reason, the network is trained on
`inverse`-mesh data and should be *tested* on `forward`-mesh data.

---

## 3. Directory layout

| Path | Content |
|---|---|
| `run_eit3d.py` | Main script: sensor → protocol → simulate (or load) data → reconstruct (`onestep`, `gn`, `tss`) → metrics, figure, files |
| `analyze_patterns.py` | Compares excitation patterns by Jacobian sensitivity (DOF, centre/wall and between-ring sensitivity) |
| `make_dataset.py` | Simulates training/validation/test data for the network (parallel, resumable) |
| `train_tss.py` | Trains the 3D TSS-ConvNet |
| `core/config.py` | All physical and numerical parameters (`SensorConfig`, `MeshSpec`, `MESH_PRESETS`, `GridSpec`) |
| `core/electrodes.py` | Electrode positions derived from the config |
| `core/patterns.py` | **Excitation patterns (2D and 3D)**, measurement patterns, `Protocol` |
| `core/mesh.py` | Structured tetrahedral mesh of the pipe, electrode surface faces |
| `core/fem.py` | CEM finite-element system, factorisation, solves |
| `forward/phantom.py` | Spherical bubbles, gas fraction per element, conductivity |
| `forward/simulate.py` | Reference and object data with noise (`Measurement`) |
| `backward/param_grid.py` | Prism parameterisation of the conductivity (classical inversion) |
| `backward/jacobian.py` | Jacobian by the adjoint method |
| `backward/regularization.py` | Priors: NOSER, Tikhonov, Laplace |
| `backward/solvers.py` | `InverseModel`, `one_step`, `gauss_newton` |
| `backward/postprocess.py` | Maxwell relation (both directions), metrics |
| `learned/tss.py` | **TSS-ConvNet** (2D and 3D TSS layers, full network) |
| `learned/voxels.py` | Voxel grid of the network output, exact voxel gas fraction, bubble sampling |
| `learned/symmetry.py` | Sensor symmetries for data augmentation, for any protocol |
| `learned/data.py` | Dataset generation, storage, noise, normalisation, torch dataset |
| `learned/infer.py` | Loading a checkpoint, protocol check, inference |
| `viz/plots.py` | Result figure (2×4 panels), VTK export |
| `tests/test_patterns_learned.py` | Consistency tests (patterns, symmetries vs. FEM, voxels, network shapes) |
| `results/` | Output (git-ignored) |

---

## 4. Sensor, coordinates and units

The model follows the real sensor (`core/config.py`):

* **Pipe**: inner diameter 124 mm by default (`--diameter`). The simulated section is 310 mm long, and
  the pipe ends are treated as insulating (homogeneous Neumann condition). The section is long enough
  that the end condition barely affects the electrode region.
* **Three electrode rings**:
  * `mid` at z = 0 with **32** electrodes (indices 0–31)
  * `top` at z = +62 mm with **16** electrodes (indices 32–47)
  * `bottom` at z = −62 mm with **16** electrodes (indices 48–63)
* Electrodes 0, 32 and 48 sit on the +x axis, and numbering runs counter-clockwise seen from above.
  Every outer-ring electrode therefore has a middle-ring electrode at **the same angle**. This matters
  for the cross-ring patterns and for the symmetry group.
* Electrodes are rectangles on the wall, 6 mm wide (circumference) × 10 mm high (z). These values are
  assumptions; adjust them with `--el-width/--el-height`.
* Water 0.05 S/m (≈ 500 µS/cm, tap water), gas 1e-5 S/m (practically insulating), contact impedance
  z_c = 5e-3 Ω m², current amplitude 1 mA.
* Coordinates: origin at the centre of the middle ring, z along the pipe axis. **Everything is in SI
  units internally**; the command line uses mm and mA.

`SensorConfig.validate()` rejects geometries where electrodes would overlap or the outer rings would
leave the simulated section.

---

## 5. Physics: the Complete Electrode Model

The measurement is quasi-static and purely resistive (no permittivity, which is fine at the low
frequencies of conductivity tomography). Inside the pipe Ω:

```
div(σ ∇u) = 0
```

The **Complete Electrode Model** (CEM, Somersalo, Cheney & Isaacson 1992) gives the boundary
conditions on the electrode surfaces e_l:

```
u + z_l σ ∂u/∂n = U_l          (contact impedance z_l between electrode metal and water)
∫_{e_l} σ ∂u/∂n dS = I_l       (the injected current flows through the electrode surface)
σ ∂u/∂n = 0                     elsewhere on the wall and at the pipe ends
Σ I_l = 0  (charge conservation),   Σ U_l = 0 (choice of ground)
```

We use the CEM, not a point-electrode model, for three reasons:

* the electrodes are large compared with the pipe (10 mm high, 6 mm wide);
* shunting by the metal changes the field near the electrodes;
* the contact impedance makes voltages *on* current-carrying electrodes unreliable, which is why they
  are masked (see §8.4).

---

## 6. Mesh

`core/mesh.py` builds a **structured, extruded tetrahedral mesh**:

1. **Cross-section**: concentric node rings, refined towards the wall with `r_k = R (k/n)^0.8`,
   because sensitivity is highest at the wall. Boundary nodes sit **exactly on every electrode edge**,
   so the electrode width is resolved without error. The cross-section is then Delaunay-triangulated.
2. **Extrusion** along z through levels that contain every electrode's upper and lower edge. Steps are
   fine on the electrodes (`dz_el`), medium between and close to the rings (`dz_near`), and coarse
   towards the pipe ends (`dz_far`).
3. **Prism → 3 tetrahedra.** Triangle vertices are sorted by global index, and every quadrilateral side
   face gets the diagonal "lower index at the bottom → higher index at the top". Both neighbouring
   prisms then split their shared face the same way, so the mesh is conforming without any search.

Why structured instead of a general mesher (gmsh/tetgen)? The electrode surfaces are resolved
exactly, there are no external dependencies, the build is fast and deterministic (≈1–2 s), and
resolution is controlled by a few numbers.

Electrode surfaces are the boundary faces whose centroid lies inside an electrode rectangle. The
computed electrode area matches the nominal one exactly (60.0 mm²); `Mesh.summary()` prints the
check.

| Preset | Use | Size |
|---|---|---|
| `fine` | Reference studies | ~100k nodes |
| `forward` | Data generation (forward problem, test data) | ~55k nodes |
| `inverse` | Classical inversion, training data | 25k nodes / 131k tets |
| `fast` | Quick tests, pattern analysis drafts | 11k nodes / 55k tets |

Each element stores its volume, P1 shape-function gradients `grad` (E×4×3), centroid, and the unit
stiffness matrix `S_e = vol_e G_e G_eᵀ`. Assembling `K(σ)` is then a single weighted sum.

---

## 7. FEM solver

`core/fem.py`. With P1 hat functions φ_i, the weak form of the CEM is the block system

```
[ K(σ) + B    C ] [u]   [0]        K_ij = ∫ σ ∇φ_i·∇φ_j dV
[ Cᵀ          D ] [U] = [I]        B_ij = Σ_l 1/z_l ∫_{e_l} φ_i φ_j dS
                                   C_il = −1/z_l ∫_{e_l} φ_i dS,   D_ll = |e_l| / z_l
```

* `B`, `C`, `D` do not depend on σ and are assembled once (`A_bnd`). Only `K(σ)` changes per
  conductivity.
* The potential is fixed by removing node 0 (grounding). The matrix is then symmetric positive
  definite. `splu` with symmetric ordering (`MMD_AT_PLUS_A`) and diagonal pivoting is about 20× faster
  than the default settings.
* One factorisation serves **all** excitation channels (multiple right-hand sides, `solve(I)` with
  I of shape L×nE). This is why simulating 112 channels costs about as much as 64.
* Electrode voltages are returned with zero mean (ground = mean of all electrodes).

Timing on this machine (loaded): `inverse` mesh factorisation ≈ 2 s, 64 solves ≈ 1.4 s; `fast` mesh
≈ 0.4 s + 0.4 s.

---

## 8. Excitation and measurement protocols

### 8.1 Representation

`core/patterns.py` describes every protocol by three arrays:

| Array | Shape | Meaning |
|---|---|---|
| `I` | L × nE | Current of every electrode in excitation channel k (each column sums to 0) |
| `M` | L × nM | Measurement functionals: datum `V[k, m] = M[:, m]ᵀ U_k` |
| `mask` | nE × nM | `True` = measurement m is used in channel k |

plus `exc` (nE × 2 source/sink pairs; `(-1, -1)` for multi-electrode channels) and `groups` (the
channel families, e.g. "64N mid: channels 0–31").

Representing a channel as a **current vector** instead of only as a pair is what makes the
multi-electrode patterns possible. Everything downstream (FEM, Jacobian, masks, symmetries, the
network) only uses `I`, `M` and `mask`.

**Current normalisation.** Every channel injects the same **total** current `amp`: the sum of the
positive entries of `I[:, k]` equals `amp`. For a pair this is the usual +amp/−amp. For a
multi-electrode pattern the current is split over many electrodes. This makes patterns comparable at
equal total current (and equal power for comparable impedance).

### 8.2 In-plane (2D) patterns — unchanged

| String | Meaning | Channels |
|---|---|---|
| `64N` | Adjacent pairs in every ring (hardware pattern) | 32 + 16 + 16 = 64 |
| `64NC` | Middle ring distance 2 (same angular step as the outer rings), outer rings adjacent | 64 |
| `adjacent`, `opposite`, `dist<k>`, `skip<k>` | Same rule in every drive ring | – |
| `mid=dist2,top=dist1,bottom=dist1` | Ring-specific rules | – |

**Backward compatibility.** All existing pattern strings give *exactly* the same channels, order and
mask as before. This was tested against the committed version, for all strings and both measurement
types. Stored datasets (e.g. `../rekon/data`) therefore remain valid.

### 8.3 3D excitation patterns — new

**Why.** With in-ring pairs (64N), the current enters and leaves the pipe in the *same* electrode
plane. The field is concentrated near that plane and near the wall: 2D EIT with three slices. Two
regions are therefore seen badly:

* the **volume between the rings** (z ≈ ±15…47 mm), where every 2D current density is small;
* the **centre of the pipe**, the classic EIT weakness, made worse by adjacent drive, whose field
  decays quickly away from the wall.

Bubbles rising through the pipe pass exactly through these regions. A 3D pattern drives current
**between different rings**, so it has to cross the volume between the planes. With a large
angular offset it also crosses the pipe axis.

**Implemented families** (`core/patterns.py`):

| String | Construction | Channels | What the current does |
|---|---|---|---|
| `<A>-<B>@<deg>` | Every electrode a of ring A (source) against the electrode of ring B nearest to angle φ_a + deg (sink) | n_A | General cross-ring rule; e.g. `top-bottom@90`, `mid-top@0` |
| `axial` | `top-mid@0 + bottom-mid@0` | 32 | Vertically along the wall between neighbouring rings |
| `skew<deg>` | `top-mid@deg + bottom-mid@deg` | 32 | Inclined, helical paths; leaves the wall for large deg |
| `through[<deg>]` | `top-bottom@deg`, default 180 | 16 | From the top ring diagonally **through the axis** to the opposite bottom electrode, across the whole ROI |
| `trig<K>[:A-B]` | Multi-electrode: ring A carries +f(φ), ring B carries −f(φ), with f = 1 (k=0) and cos kφ, sin kφ (k = 1…K) | 2K+1 | Axial current with angular modulation; 3D extension of the trigonometric patterns |
| **`64N3D`** | `64N + axial + through` (preset) | **112** | Recommended: hardware 2D pattern plus both cross-ring families |
| `64NC3D` | `64NC + axial + through` | 112 | – |
| `file.csv` | Two columns → pairs; L columns → one current vector per row | – | Custom patterns |

Parts can be combined freely with `+`, e.g. `64N+through+skew90`. Only rings listed in `--drive-rings`
may inject current, and a pattern that needs another ring fails with a clear message.

**Hardware notes.**

* All **pair** patterns (`axial`, `skew`, `through`, `A-B@deg`, `64N3D`) need only one current source
  and a multiplexer. Any 2 of the 64 electrodes can be selected, so they should run on the existing
  64×64 hardware.
* `trig<K>` needs **one current source per electrode** (or at least per ring), because many electrodes
  inject at once. It is included as an option and for comparison.

**Design decisions.**

* Partners are chosen **by angle** ("nearest electrode at φ + offset"), not by index arithmetic. The
  rule then works for any ring sizes (16 ↔ 32), and for `<A>-<B>` the angle offset has the same
  meaning on every ring.
* `axial` was already present. It is now implemented through the general cross-ring rule, with
  identical output.
* For `trig`, cos/sin(kφ) sum to zero *on each ring*, so the k ≥ 1 channels would even work on one
  ring. The antisymmetric A/B arrangement makes the field axial. K is limited to n_min/2, because
  higher modes alias onto lower ones. Modes that vanish identically, e.g. sin 8φ on 16 electrodes, are
  dropped.

### 8.4 Measurement patterns and mask

| String | Datum | nM |
|---|---|---|
| `single` | Potential of every electrode against the mean of all electrodes (`M = Id − 1/L`), as on the hardware's 64×64 matrix | 64 |
| `adjacent` | Difference between neighbouring electrodes in each ring | 64 |

**Mask.** Every measurement that involves an electrode carrying current in that channel is discarded.
Such a voltage is dominated by the contact impedance (I·z_c/|e|), which is unknown and drifts in
practice. For multi-electrode channels, "carrying current" means |I_l| > 1e-9·amp, so all electrodes
of both rings are excluded and only the remaining ring is measured.

Data counts with `single`: `64N` 64 × 62 = 3968, `64N3D` 112 × 62 = 6944.

### 8.5 How much do the 3D patterns help? (`analyze_patterns.py`)

For each pattern, the Jacobian J at homogeneous water (2400 prism parameters, `inverse` mesh) is
divided by **one absolute noise level shared by all patterns**:
σ_n = rms(V_ref of 64N) · 10^(−60/20) = 20.9 µV.

A relative noise level (SNR per pattern) would penalise patterns that produce large voltages. With the
same hardware, the noise per measurement is what stays constant.

| Pattern | Channels | Data | DOF | S_centre | S_wall | Centre/wall | S_gap | max abs V |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `64N` | 64 | 3968 | 1000 | 244 | 8290 | 0.029 | 0.09 | 131 mV |
| `64NC` | 64 | 3968 | 1000 | 321 | 10400 | 0.031 | 0.10 | 182 mV |
| `64N+axial` | 96 | 5952 | 1029 | 821 | 12700 | 0.065 | 0.20 | 229 mV |
| `64N+through` | 80 | 4960 | 1015 | 909 | 10400 | 0.088 | 0.19 | 190 mV |
| **`64N3D`** | 112 | 6944 | **1037** | **1200** | 14100 | **0.085** | **0.22** | 229 mV |
| `64N+trig4` | 73 | 4320 | 1002 | 258 | 8370 | 0.031 | 0.10 | 131 mV |

* **DOF** = number of singular values of J/σ_n above 1: parameter combinations whose effect on the data
  exceeds the noise.
* **S** = column norm of J/σ_n per unit volume (sensitivity): S_centre for r < R/3, S_wall for
  r > 2R/3.
* **S_gap** = sensitivity of the layers between the rings, relative to the layers in the electrode
  planes.

What the table shows:

* **Centre: about 5× more sensitivity** (244 → 1200). `through` alone gives almost 4×, because its
  current crosses the axis. Relative to the wall, the centre improves about 3× (0.029 → 0.085).
* **Between the rings: about 2.4× more** (S_gap 0.09 → 0.22). This is the volume that 2D patterns barely
  see.
* The **whole singular spectrum** rises by 1.4–2.5× (left panel of `results/patterns/patterns.png`),
  i.e. everything is measured with better SNR, not only selected modes.
* DOF grows only moderately (1000 → 1037). At 60 dB the number of resolvable modes is limited by the
  fast spectral decay, which no pattern can change. The gain shows up as better SNR of the existing
  modes and much more uniform sensitivity.
* `64NC` gives a modest gain (larger dipole spacing in the middle ring).
* `trig4` barely helps **at equal total current**. Its 1 mA is spread over 32 electrodes, so the
  current density near each electrode is small, and the 9 channels carry little independent
  information. With one source per electrode and *per-electrode* current limits, the comparison would
  look different (not modelled).
* Cost: more channels mean a longer frame time on hardware. `64N3D` has 112 instead of 64 channels
  (+75 %), and the FEM simulation is barely slower (one factorisation for all channels).

Reproduce with `python analyze_patterns.py` (≈10 min on the `inverse` mesh; `--mesh fast` gives
the same picture in ≈4 min).

<!-- COMPARE_PLACEHOLDER -->

---

## 9. Forward simulation: phantoms and noise

**Phantom** (`forward/phantom.py`). Gas bubbles are spheres (`Bubble(center, radius)`). Random bubbles
are placed uniformly over the cross-section, do not overlap, and keep a 2 mm gap to the wall. The
conductivity of each tetrahedron is mixed linearly from its gas volume fraction f:

```
σ_e = (1 − f) σ_water + f σ_gas
```

f is estimated from 27 fixed sample points per element (random barycentric weights with a fixed seed).
Bubbles smaller than an element, or cut by element faces, therefore change σ smoothly instead of "all
or nothing". This matters for small bubbles and for the difference between the forward and inverse
mesh.

**Simulation** (`forward/simulate.py`). Two solves on the same mesh: reference (pure water) and object
(with bubbles). **Noise model**: white Gaussian noise with standard deviation
`rms(V_ref) · 10^(−SNR/20)`, added independently to the reference and the object frame. The difference
data `dv = v_obj − v_ref` therefore carry √2 times that noise. `Measurement.save` stores `v_ref`,
`v_obj`, `exc`, `I`, `mask`, `pattern` and `measurement`.

---

## 10. Classical reconstruction

**Parameterisation** (`backward/param_grid.py`). The unknown conductivity lives on coarse prisms
(cross-section triangle × axial layer): 5 radial rings × 32 boundary points → 160 triangles, layers of
12.5 mm from 30 mm below the bottom ring to 30 mm above the top ring → 15 layers, 2400 parameters.
Each FEM element belongs to the prism that contains its centroid (`P`, E × n sparse). Elements outside
the ROI keep σ_water. Why prisms: far fewer unknowns than elements (2400 vs. 131k), independent of the
FEM mesh, and naturally aligned with the ring geometry.

**Jacobian** (`backward/jacobian.py`, adjoint / Geselowitz method). For channel d with field u_d, and
measurement functional m with "adjoint field" v_m (the field obtained when M_m itself is injected as a
current pattern):

```
∂V_(d,m) / ∂σ_e = − ∫_e ∇u_d · ∇v_m dV  = − vol_e (∇u_d · ∇v_m)     (P1: constant gradients)
```

This needs only **nE + nM** solves for the whole Jacobian: 112 + 64 for `64N3D`, not one solve per
parameter. `--check-jacobian` compares one column with a finite difference.

**Priors** (`backward/regularization.py`). Each is scaled to trace(R) = trace(JᵀJ), so λ is
dimensionless:

* `noser`: diag(JᵀJ) (Cheney et al. 1990);
* `tikhonov`: identity;
* `laplace` (default): graph Laplacian of the prism neighbourhood (smoothness), plus a small identity.

**Solvers** (`backward/solvers.py`):

* `one_step`: linearised difference imaging, `Δσ = (JᵀJ + λR)⁻¹ Jᵀ dv`.
* `gauss_newton`: regularised iterative GN on difference data. The target is
  `V* = F(σ_bg) + (v_obj − v_ref)`, so the model error of the reference cancels. Each iteration rebuilds
  J, uses backtracking line search, and projects onto `σ ≤ σ_water` (bubbles can only lower σ).

**Gas fraction** (`backward/postprocess.py`). Maxwell's relation for non-conducting spheres in a
conducting liquid:

```
σ_mix/σ_w = 2(1−α)/(2+α)    ⇔    α = 2(σ_w − σ)/(2σ_w + σ)
```

Both directions are implemented: `maxwell_gas_fraction`, and `maxwell_conductivity` (new, used to
convert the network output back to σ).

**Metrics**: correlation of true and reconstructed gas fraction (per prism), gas volume and void
fraction in the ROI, and localisation (gas-weighted centroid within 30 mm of each true bubble).

---

## 11. Learned reconstruction: the 3D TSS-ConvNet

### 11.1 Why a learned method, why TSS

Classical reconstruction is fast and well understood, but the image is blurred by the regulariser.
The linearisation underestimates large bubbles, and λ is a compromise between noise and resolution.
A network trained on many simulated phantoms can learn the prior ("there are a few spherical bubbles in
water"). It can deliver sharp images, with a forward pass of ≈ 0.1 s on CPU.

**TSS-ConvNet** (Ameen, Sack & Pöschel 2024, *Physiol. Meas.* 45 045006) was designed for EIT. Its
key point: EIT is a *global* problem, because every voltage depends on the conductivity *everywhere*.
A plain CNN has a local receptive field and needs many layers before information from distant
measurements meets. TSS-ConvNet adds **spectral paths** (convolution in Fourier space = global
receptive field in a single layer) and a **truncated spectral path** (keeps only the strongest Fourier
modes = de-noising). In 2D it clearly outperformed a ConvNet and an FC network (paper: CC 0.988 vs.
lower, RE 0.122 ≈ half of ConvNet).

### 11.2 The TSS-Conv layer (as in the paper)

Each layer has three inputs (spatial, spectral, truncated) and three paths. Every path starts with a
**scaling unit** λ_s: AvgPool for s < 1, transposed convolution ("Deconv") for s > 1, 1×1 conv for
s = 1, each followed by BN + ReLU.

```
spatial    f_sptl = Conv1x1( ReLU(BN( Conv3x3( λ_s(X_sptl) ))) )                 local
spectral   f_spc  = Conv1x1( iFFT( ReLU(BN( Conv1x1_freq( FFT(λ_s(X_spc)) ))) ) )   global
truncated  f_t    = same as f_spc, but after the FFT only the fraction r of Fourier modes
                    with the largest magnitude is kept per feature map               global, de-noised

exchange (paper Eq. 4–6):
X_sptl' = ReLU(BN(f_sptl + f_t))
X_spc'  = ReLU(BN(f_spc  + f_t))
X_t'    = ReLU(BN(f_sptl + f_spc))
```

Every output mixes two paths, so local and global information are exchanged in every layer.
`learned/tss.py` implements `Rescale`, `SpectralUnit` and `TSSLayer` **dimension-agnostic**: the same
code runs as a 2D layer (`rfft2`, Conv2d) and as a 3D layer (`rfftn` over 3 axes, Conv3d).

The truncation (`SpectralUnit.truncate`) computes |X| per (sample, channel), takes the k-th largest
value with k = round(r · n_modes) as threshold, and zeroes everything below it.

### 11.3 From 2D to 3D: the architecture

The paper maps a 16×13 measurement field to a 64×64 **image** in the *same* 2D space (Deconv layers).
In our problem, the input is a measurement matrix (channel × electrode) and the output is a **volume**.
Rows and columns of the measurement matrix are *not* spatial coordinates of the pipe, so no
convolution can map one onto the other locally. The network therefore has three parts:

```
input      dV matrix  nE × nM  (+ mask channel)                         e.g. 2 × 112 × 64 (64N3D)
stem       3 × [Conv3x3 + BN + ReLU], the last with stride 2            64 × 56 × 32
encoder    2D TSS layers in MEASUREMENT space
             (64, r=0.9, s=1) → (128, r=1, s=0.5) → (64, r=1, s=1) → (128, r=0.9, s=1)
                                                                         3 paths × 128 × 28 × 16
lift       concat 3 paths → Conv3x3 → BN, ReLU → AdaptiveAvgPool 8×8
           → Dropout(0.1) → Linear(32·64 → 32·4·4·4) → ReLU              latent 32 × 4 × 4 × 4
decoder    3D TSS layers in VOLUME space, each s = 2 (Deconv up)
             (48, r=0.9) → 8³,  (32, r=0.9) → 16³,  (16, r=1) → 32³      3 paths × 16 × 32³
head       concat → Conv3d 3×3×3 → BN, ReLU → Conv3d 1×1 → sigmoid
           × inside-mask                                                 gas fraction 32 × 32 × 32
```

≈5.5 M parameters at `--width 1`; the lift's Linear layer holds ~4 M of them.

The parts and the reasons for them:

* **Encoder in measurement space (2D TSS).** Neighbouring rows are neighbouring channels of the same
  family, and neighbouring columns are neighbouring electrodes. Local structure therefore exists
  (smooth in angle, see the paper's 16×13 arrangement). The spectral paths combine all channels and
  electrodes globally. The groups are stacked in pattern order (64N mid, top, bottom, axial, through),
  so each family forms a contiguous block of rows.
* **Lift = the bottleneck.** Global pooling to 8×8 followed by a fully connected layer: a learned,
  global map from measurement space to a coarse volume. The adaptive pooling makes the architecture
  independent of nE × nM. The same code works for 64×64 (64N), 112×64 (64N3D) and 9×32 (trig4).
  The *weights* are protocol-specific, since a network is trained for one protocol.
* **Decoder in volume space (3D TSS).** This mirrors the paper's last three TSS layers with s = 2, which
  upsample the image there. Here they upsample the volume. The **3D FFT** gives every voxel a global
  receptive field over the whole volume. That matters because a bubble changes the reconstruction far
  from itself (blurring and artefacts of a linear lift), and the decoder can clean up globally.
  Truncated paths suppress weak, noise-like modes.
* **Output = gas volume fraction** in [0, 1] (sigmoid). Bias initialised to −4, so the network starts at
  ≈2 % ("almost no gas") and does not have to learn the background first. The output is multiplied by
  the inside mask, so voxels outside the pipe are 0.
* **Mask channel.** A constant second input channel (1 = valid entry). Without it, a masked 0 would be
  indistinguishable from a real "no change" value.
* **Padding.** Input is zero-padded to a multiple of 4 (stride-2 stem + one s = 0.5 layer), so odd
  protocol sizes work.

### 11.4 Deliberate deviations from the paper

| Paper | Here | Why |
|---|---|---|
| 2D → 2D image | 2D measurement → **3D volume** (2D TSS encoder, learned lift, **3D TSS decoder**) | The problem is 3D; rows/columns of the data are not spatial coordinates |
| Separate 1×1 convs for **magnitude and phase**, each with BN + ReLU | Default `reim`: 1×1 conv on stacked (Re, Im) as in the Fast Fourier Convolution the paper builds on; `--mode ampphase` = paper variant | ReLU on a phase in (−π, π] discards half the phase information; (Re, Im) mixing is linear and well conditioned |
| Input standardised **per sample** (zero mean, unit std) | dV / rms(V_ref) / global scale | Per-sample standardisation removes the amplitude, and the amplitude carries the **gas volume** |
| Output = per-sample standardised log-conductivity | Gas volume fraction (sigmoid) | Void fraction and bubble volume can be read off directly; physically bounded |
| 64–1024 channels, GPU | 16–128 channels (`--width` scales), CPU | Training on CPU must be feasible; `--width 2` for a GPU |
| Noise-free training | Random SNR 40–80 dB per sample and epoch | Robustness to measurement noise (the paper reports clear degradation with noise) |
| No augmentation | Exact sensor-symmetry augmentation (§11.6) | ×64 effective data for free |
| Adam, warm-up 5 epochs at 1e-3, then cosine to 1e-6, MSE | Same (AdamW, small weight decay), MSE weighted by the inside fraction | As in the paper |

### 11.5 Training data (`make_dataset.py`, `learned/data.py`)

* **Phantoms**: 1–5 bubbles, diameter 8–30 mm, centres between the outer rings ±10 mm, non-overlapping
  (`learned/voxels.sample_bubbles`).
* **Simulation**: CEM on the `inverse` mesh (training/validation) or the `forward` mesh (test). One
  factorisation per sample, all channels as right-hand sides. Parallel worker pool, one process per
  core with `OMP_NUM_THREADS=1`. About 5–6 s per sample per worker on the `inverse` mesh
  (≈1.5 s on `fast`).
* **Stored**: the **clean** difference matrix `dv` (nE × nM, float32, masked entries 0) and the bubble
  parameters, *not* the voxel image. Shards of 500 samples (`shard_XXXX.npz`) plus `meta.npz` with the
  complete protocol (I, M, mask, groups), sensor, mesh and `rms_ref`. A run can be interrupted and
  restarted: seeds already present are skipped.
* **Why store clean data and bubbles?** Noise and symmetry are drawn anew every epoch, so one FEM solve
  becomes many different training samples. The target is computed exactly from the bubble parameters
  (`VoxelGrid.gas_fraction`, 4³ sub-samples per voxel) and does not depend on the FEM mesh.
* **Format compatibility**: the format is a superset of `../rekon/make_dataset.py`. The 64N data there
  can be used with `train_tss.py` directly; `sensor_from_meta` rebuilds the protocol and checks that it
  matches.
* **Voxel grid** (`learned/voxels.VoxelGrid`): 32 × 32 × 32 voxels over [−R, R]² × [z_bottom − 30 mm,
  z_top + 30 mm] → 3.9 × 3.9 × 5.8 mm. `inside()` gives the fraction of each voxel inside the pipe,
  which is the weight in loss and metrics.

### 11.6 Symmetry augmentation (`learned/symmetry.py`)

The sensor is invariant under a group of geometric transforms T:

* rotation by multiples of 2π / gcd(32, 16, 16) = 22.5° (16 rotations);
* mirror y → −y;
* flip z → −z (top ↔ bottom ring).

That gives up to 16 × 2 × 2 = **64** transforms. T permutes the electrodes, l → perm[l]. If the
transformed phantom is measured, the physics is identical up to relabelling:

```
if  I[:, k'] = s_k · (I[:, k] permuted)   and   M[:, m'] = t_m · (M[:, m] permuted),   s, t ∈ {±1}
then the data of the transformed phantom are   V'[k', m'] = s_k t_m V[k, m]
```

The implementation finds k', s_k (and m', t_m) by matching **current vectors** (and measurement
vectors) through a hash table, not by matching pairs. It therefore works for 3D pairs, multi-electrode
patterns and both measurement types. Transforms under which the protocol does not map onto itself are
rejected automatically:

| Protocol | Valid transforms |
|---|---|
| `64N`, `64N3D` | 64 (all) |
| `skew45` | 32 (the mirror maps @45° to @−45°) |
| `trig3`, `64N+trig2` | 16 (cos/sin are not permuted by most rotations) |

**Check against the FEM**: data of a simulated phantom, transformed with T, were compared with a
*new simulation* of the transformed phantom (64N3D). The relative error was 0.2 % (rotation) and
0.7 % (rotation + mirror + flip); the residual is the slight asymmetry of the mesh. With a
deliberately wrong transform the error is 97 %. This test is in `tests/`.

### 11.7 Noise and normalisation

* **Noise** (`learned/data.add_noise`): the same model as `forward/simulate.py`, std =
  rms(V_ref) · 10^(−SNR/20) on each frame, so √2 on the difference. SNR is uniform in [40, 80] dB per
  sample, and only the unmasked entries get noise.
* **Network input**: `x = dV / rms(V_ref) / x_scale`. Dividing by the reference rms makes the input
  dimensionless, independent of the current amplitude, and to first order independent of the water
  conductivity. `x_scale` is a single global number (the rms of the training inputs) so that inputs are
  O(1).
* **At inference** (`learned/infer.py`), rms(V_ref) is taken from the **measured** reference frame (not
  the training reference). This calibrates unknown current amplitude, amplifier gains and water
  conductivity to first order. `calibrate=False` uses the training value.

### 11.8 Loss, optimiser, metrics (`train_tss.py`)

* **Loss**: MSE over all voxels, each weighted by its inside-pipe fraction (paper Eq. 17).
* **Optimiser**: AdamW (lr 1e-3, wd 1e-5). Constant LR for `--warm` = 5 epochs, then cosine decay to
  1e-6 (paper Sec. 2.4).
* **Validation**: a separate directory (`--val`) or a random 5 % split, with **fixed** noise (the same
  every epoch, so epochs are comparable) and no augmentation. Metrics per sample, as in the paper:
  * MSE;
  * relative error RE = ‖p − t‖/‖t‖;
  * correlation coefficient CC (all inside-weighted).
* **Checkpoints**: `best.pt` (lowest val MSE), `last.pt`, `log.json`. A checkpoint contains everything
  needed for inference: model arguments, weights, `x_scale`, `rms_ref`, the protocol (`I`, `mask`,
  `pattern`), the voxel grid and the training arguments.

### 11.9 Inference and integration in `run_eit3d.py`

`python run_eit3d.py --pattern 64N3D --method tss --checkpoint runs/.../best.pt`

1. `TSSReconstructor.load` rebuilds the network from the checkpoint.
2. `check_protocol` compares the currents and mask of the current protocol with those used in
   training. A network trained for `64N3D` refuses `64N` data with a clear error, instead of silently
   producing garbage.
3. Voxel gas fraction → **averaged onto the same prism grid** as the classical methods
   (`VoxelGrid.to_params`) → σ by Maxwell. All metrics (correlation, gas volume, localisation) and the
   axial profile are thereby computed **identically for all methods**.
4. The figure shows the slices and 3D view at **full voxel resolution**. `reconstruction.npz`
   additionally contains `gas_voxels`. A voxel-level correlation and gas volume are printed too.

No FEM mesh is built for `--method tss`. One frame takes ≈ 0.1 s on CPU, after a one-off ≈ 6 s for
importing torch and loading the checkpoint.

### 11.10 Compute cost (CPU, this machine)

| Step | Cost |
|---|---|
| Data: 10,000 samples, `inverse` mesh, 11 workers | ≈ 1.5 h (`../rekon`: 4000 samples in 38 min) |
| Training: forward + backward | ≈ 0.5 s per sample on 2 threads (machine fully loaded); expect a few minutes per epoch of 10k samples with 8–12 free threads |
| Inference | ≈ 0.1 s per frame (plus ≈ 6 s one-off for importing torch and loading the checkpoint) |

`--width 0.5` roughly quarters the cost, for quick experiments.

---

## 12. Command-line reference

### `run_eit3d.py`

| Option | Default | Meaning |
|---|---|---|
| `--diameter` | 124 | Pipe diameter [mm] |
| `--pattern` | `64N` | Excitation pattern (§8) |
| `--measurement` | `single` | `single` or `adjacent` |
| `--drive-rings` | `mid,top,bottom` | Rings allowed to inject current |
| `--length`, `--ring-spacing`, `--el-width`, `--el-height` | 310, 62, 6, 10 | Geometry [mm] |
| `--current`, `--sigma-water` | 1 mA, 0.05 S/m | Physics |
| `--n-bubbles`, `--bubble-d DMIN DMAX`, `--bubbles "x,y,z,r; ..."`, `--seed` | 5, 12–26 mm | Phantom |
| `--snr` | 60 | dB w.r.t. rms(V_ref), `inf` = no noise |
| `--data file.npz` | – | Reconstruct external `v_ref`/`v_obj` (must match the protocol) |
| `--fwd-mesh`, `--inv-mesh` | `forward`, `inverse` | Mesh presets |
| `--method` | `onestep` | `onestep`, `gn`, **`tss`** |
| `--checkpoint` | – | TSS checkpoint (for `--method tss`) |
| `--prior`, `--lam`, `--iter`, `--no-bound`, `--voxel-dz`, `--check-jacobian` | `laplace`, 0.03, 4 | Classical inversion |
| `--out`, `--show`, `--vtk` | `results/` | Output |

### `analyze_patterns.py`

`--patterns P1 P2 ...` (the first one is the reference for the singular-value ratio), `--measurement`,
`--diameter`, `--snr` (noise of the `--reference` pattern, default 64N at 60 dB), `--mesh`, `--out`.

### `make_dataset.py`

`--out` (required), `--n`, `--pattern` (default `64N3D`), `--measurement`, `--diameter`,
`--drive-rings`, `--mesh`, `--n-min/--n-max` (bubble count), `--d-min/--d-max` (diameter, mm),
`--seed` (sample i uses seed·10⁷ + i; use different seeds for train/val/test!), `--workers`,
`--shard`.

### `train_tss.py`

`--data` (required), `--val` or `--val-frac`, `--out`, `--epochs 60`, `--warm 5`, `--batch 32`,
`--lr 1e-3`, `--lr-min 1e-6`, `--wd`, `--snr-min 40`, `--snr-max 80`, `--no-aug`, `--nxy 32`,
`--nz 32`, `--mode reim|ampphase`, `--width 1.0`, `--threads`, `--workers`, `--limit` (debug),
`--seed`.

---

## 13. Output files

| File | Content |
|---|---|
| `results/data.npz` | `v_ref`, `v_obj` (noisy, masked vectors), `exc`, `I`, `mask`, `pattern`, `measurement`, `noise_std` |
| `results/reconstruction.npz` | `sigma`, `dsigma`, `gas`, `true_gas` (per prism), `centroid`, `volume`, `z_edges`, `exc`, `I`; with TSS also `gas_voxels`, `voxel_xy`, `voxel_z` |
| `results/result.png` | 2×4 figure: phantom 3D, reconstruction 3D, axial gas profile, difference data, 3 horizontal slices, 1 vertical slice |
| `results/*.vtu` | With `--vtk`: phantom and reconstruction on the FEM meshes (ParaView) |
| `results/patterns/` | `patterns.md` (table), `patterns.png` (spectra, sensitivity vs. z and r), `patterns.npz` |
| `runs/<name>/` | `best.pt`, `last.pt`, `log.json` |
| `data/<name>/` | `meta.npz`, `shard_XXXX.npz` |

---

## 14. What has been verified

Automated in `tests/test_patterns_learned.py` (`python tests/test_patterns_learned.py`):

* **Protocol invariants** for 12 patterns × 2 measurement types:
  * current columns sum to zero;
  * total injected current = amp;
  * no used measurement touches a current-carrying electrode;
  * the groups cover all channels.
* **Backward compatibility** of the channel order (and, during development, full equality of
  exc/I/mask against the committed `patterns.py` for all old pattern strings).
* **Cross-ring geometry**: `through` goes top → bottom, diametrically opposite.
* **Symmetries**:
  * the number of valid transforms per pattern;
  * the mask is preserved;
  * **augmented data = new FEM simulation** of the transformed phantom (error < 3 %, measured
    0.2–0.7 %).
* **Voxel gas volume** of a bubble equals the sphere volume within 5 %.
* **Network**: output shapes and range [0, 1] for 64×64, 112×64 and 9×32 inputs.

Manually:

* end-to-end smoke test (48 samples → 2 epochs → `run_eit3d.py --method tss`);
* the protocol-mismatch error;
* the classical comparison of §8.5–8.6;
* `analyze_patterns.py` on the `fast` and `inverse` meshes (consistent results).

**Not done yet: a full training run of the 3D TSS-ConvNet.** While this was implemented, the CPU was
fully occupied by the three trainings in `../rekon/`. Its reconstruction quality is therefore still
unknown. The smoke-test network is untrained, and its output says nothing.

---

## 15. Limitations and next steps

* **Train and evaluate the 3D TSS-ConvNet** on `64N3D` (and for comparison on `64N`, e.g. with the
  existing `../rekon/data`). Then evaluate on `forward`-mesh test data against GN.
* **Hardware**: the frame time for 112 channels, and whether the multiplexer allows cross-ring pairs
  (it should, if any electrode pair can be selected). Then measure `axial` / `through` on the
  experimental setup and compare with the simulation.
* **Model errors the network has not seen**:
  * contact impedance varying per electrode;
  * electrode position errors;
  * temperature-dependent σ_water;
  * non-spherical bubbles and bubble swarms.
  Randomise these in `make_dataset.py` before applying the network to measured data.
* **Multi-electrode patterns** were compared at equal *total* current. With per-electrode current
  limits they might be competitive; that needs a hardware decision first.
* **Pattern optimisation**: `analyze_patterns.py` makes it easy to evaluate further candidates
  (`skew<deg>`, `through<deg>`, `A-B@deg`). A greedy selection of channels by DOF/centre sensitivity
  would be a natural extension.
* **Resolution of the voxel grid** (3.9 × 3.9 × 5.8 mm) is set by `--nxy/--nz`. Both must be divisible
  by 8 with the default decoder.

---

## 16. References

* A. A. Ameen, A. Sack, T. Pöschel, *TSS-ConvNet for electrical impedance tomography image
  reconstruction*, Physiol. Meas. 45 (2024) 045006. (`../z_Literatur/`)
* E. Somersalo, M. Cheney, D. Isaacson, *Existence and uniqueness for electrode models for electric
  current computed tomography*, SIAM J. Appl. Math. 52 (1992).
* M. Cheney, D. Isaacson, J. Newell, S. Simske, J. Goble, *NOSER: an algorithm for solving the inverse
  conductivity problem*, Int. J. Imaging Syst. Technol. 2 (1990).
* D. Isaacson, *Distinguishability of conductivities by electric current computed tomography*, IEEE
  TMI 5 (1986) — optimal (trigonometric) current patterns.
* L. Chi, B. Jiang, Y. Mu, *Fast Fourier Convolution*, NeurIPS 2020.
* Z. Li et al., *Fourier Neural Operator for parametric PDEs*, ICLR 2021.
* A. Adler, R. Guardo, *Electrical impedance tomography: regularized imaging and contrast detection*,
  IEEE TMI 15 (1996) — difference imaging.
* J. C. Maxwell, *A Treatise on Electricity and Magnetism* (1873) — conductivity of dispersions.
