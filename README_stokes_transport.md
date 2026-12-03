# Polarized Stokes–Mueller Transport with CHERAB SOLPS

This document explains how to run **polarized Stokes–Mueller radiative transport** on SOLPS divertor and edge plasmas using the `feature/polarized-stokes-transport` branch of **CHERAB SOLPS** (together with the matching `feature/polarized-stokes-transport` branches of `raysect` and `cherab-core`).

> **Installation note (existing environments):** Running `pip install` into an active Python/conda environment overwrites the existing installation in that environment. To keep an existing installation untouched, install into a fresh environment (e.g., `mamba create -n cherab-stokes python=3.11 && mamba activate cherab-stokes`). To overwrite an existing `raysect` / `cherab` / `cherab-solps` installation cleanly when version numbers are unchanged (avoiding `Requirement already satisfied` on dependencies), run:
> ```bash
> pip install --upgrade --force-reinstall --no-deps \
>   "git+https://github.com/gronchi/raysect.git@feature/polarized-stokes-transport" \
>   "git+https://github.com/gronchi/cherab-core.git@feature/polarized-stokes-transport" \
>   "git+https://github.com/gronchi/cherab-solps.git@feature/polarized-stokes-transport"
> ```

---

## 1. How SOLPS Integrates with Polarized Transport

A SOLPS `Plasma` created by `sim.create_plasma()` (via `load_solps_from_raw_output`, `load_solps_from_balance`, or MDSplus loaders) already carries:

- The 2D axisymmetric SOLPS quadrangle mesh, electron/ion/neutral densities, temperatures, and bulk velocities.
- The 3D magnetic field $\mathbf{B}(\mathbf{r})$ (`plasma.b_field`), which directly sets the local quantization axis $\hat{\mathbf{b}}$ and Zeeman splitting magnitude $|\mathbf{B}|$ at every step along a ray.

On `feature/polarized-stokes-transport`, you can observe any SOLPS plasma with full spectral Stokes $[I, Q, U, V](\lambda)$ transport on **CPU** or **GPU (Apple Metal / NVIDIA CUDA)** with minimal changes to existing SOLPS scripts.

---

## 2. Emission Models: Zeeman-Polarized vs. Cached `SOLPSLineEmitter`

| Model | Emitted Stokes State | Reflection Polarization | Best Used For |
| :--- | :--- | :--- | :--- |
| `ExcitationLine(..., lineshape=ZeemanTriplet)` / `RecombinationLine(..., lineshape=ZeemanTriplet)` | Full magnetized $\pi$ and $\sigma^\pm$ Stokes $[I, Q, U, V](\lambda)$ with Doppler shift | Full Mueller reflection on metallic/oxidized/rough walls | High-field Zeeman spectroscopy, polarimetry, $f_{\mathrm{refl}}$ & $\delta_{\mathrm{pol}}$ studies |
| `SOLPSLineEmitter` (or `GaussianLine` / `Bremsstrahlung`) | Unpolarized $[I(\lambda), 0, 0, 0]^T$ | Acquires linear/elliptical polarization via metallic wall Fresnel/pBRDF Mueller matrices | Fast cached-emissivity studies of wall-reflection-induced polarization |

---

## 3. End-to-End Example: Polarized Divertor Sightline on a SOLPS Plasma

```python
import numpy as np
from raysect.core import Point3D, Vector3D, rotate_basis, translate
from raysect.optical import World, ConstantSF
from raysect.optical.library.metal import Tungsten
from raysect.optical.material.polarised import ThinFilmConductor, PolarisedMixture, LinearPolariser
from raysect.optical.observer import FibreOptic, StokesSpectralPipeline0D, observe_stokes

from cherab.core.atomic import Line, deuterium
from cherab.core.model import ExcitationLine, RecombinationLine
from cherab.core.model.lineshape import ZeemanTriplet
from cherab.core.gpu import GPUEngine, is_gpu_available
from cherab.openadas import OpenADAS
from cherab.solps import load_solps_from_raw_output

# 1. Load SOLPS simulation and build Plasma
sim = load_solps_from_raw_output("demos/data/raw")
plasma = sim.create_plasma()
plasma.atomic_data = OpenADAS(permit_extrapolation=True)

# 2. Attach Zeeman-polarized D-alpha excitation and recombination models
d_alpha = Line(deuterium, 0, (3, 2))
plasma.models = [
    ExcitationLine(d_alpha, lineshape=ZeemanTriplet),
    RecombinationLine(d_alpha, lineshape=ZeemanTriplet),
]

# 3. Assemble world with plasma and polarized metallic first wall
world = World()
plasma.parent = world

w = Tungsten()
# Example: rough oxidized tungsten divertor tiles (or use RoughConductor / PolarisedMixture)
wall_material = ThinFilmConductor(
    index=w.index,
    extinction=w.extinction,
    film_index=ConstantSF(2.3),   # e.g., WO3 film
    thickness_nm=35.0,
    roughness=0.15,
)
# Load your machine first wall mesh with `material=wall_material` and `parent=world`

# 4. Configure a polarized FibreOptic sightline
pipe = StokesSpectralPipeline0D(
    ref_axis=Vector3D(0, 1, 0),
    record_bounces=True,
)
fibre = FibreOptic(
    pipelines=[pipe],
    acceptance_angle=2.0,
    radius=0.002,
    min_wavelength=655.5,
    max_wavelength=656.7,
    spectral_bins=240,
    pixel_samples=128,
    ray_max_depth=4,
    parent=world,
    transform=translate(2.5, 0.0, -0.5) * rotate_basis(Vector3D(-1, 0, -0.4), Vector3D(0, 0, 1)),
)

# 5a. GPU-accelerated full Stokes observation (Metal on macOS / CUDA on Linux)
if is_gpu_available():
    fibre.render_engine = GPUEngine()
res_gpu = observe_stokes(fibre, record_bounces=False, use_gpu=True)

# 5b. Bounce-resolved CPU observation to compute reflected fraction f_refl(lambda)
res_cpu = observe_stokes(fibre, record_bounces=True, use_gpu=False)
f_refl = res_cpu.f_refl()  # (I_full - I_direct) / I_full per wavelength bin

# 5c. Compare against unpolarized scalar transport on the exact same sightline
from raysect.optical.observer import observe_stokes_0d
res_scalar = observe_stokes_0d(fibre, samples=128, max_depth=4, scalar_mode=True)
delta_pol = res_cpu.delta_pol(res_scalar.I)  # (I_Stokes - I_scalar) / I_scalar
```

---

## 4. Observing a `FibreOpticGroup` or 2D `PinholeCamera`

- **Multi-chord fan (`FibreOpticGroup`)**: Loop over `group.observers` and call `observe_stokes(obs, use_gpu=True)` on each `FibreOptic` chord (each chord inherits the group transform via `obs.to_root()`).
- **2D Polarimetric Divertor Camera (`PinholeCamera`)**: Attach `GPUEngine()` to `camera.render_engine` and call `res = observe_stokes(camera, use_gpu=True)`. The returned `StokesObservation2D` provides `res.mean` of shape `(nx, ny, 4, bins)` and wavelength-integrated Stokes images `res.power` of shape `(nx, ny, 4)`.

---

## 5. Precomputing a SOLPS-Mesh Mueller Transfer Operator

For fast tomographic inversions or parameter scans over SOLPS divertor emissivities, precompute the linear Mueller transfer operator $\mathbf{G}_{d,v,a}(\lambda)$ using `cherab.tools.polarimetry.compute_mueller_transfer_operator`:

```python
from cherab.tools.polarimetry import (
    compute_mueller_transfer_operator,
    apply_mueller_transfer_operator,
)

# Map each 3D point to a flattened SOLPS cell index (or -1 outside the SOLPS mesh)
def solps_voxel_locator(pt: Point3D) -> int:
    r = np.hypot(pt.x, pt.y)
    z = pt.z
    # Return cell index in [0, n_cells) or -1 if outside mesh
    ...

G = compute_mueller_transfer_operator(
    world=world,
    rays=chord_rays,
    voxel_locator=solps_voxel_locator,
    n_voxels=n_cells,
    b_field_fn=plasma.b_field,
    step=0.01,
    samples_per_ray=32,
    max_depth=4,
)

# Evaluate detector Stokes spectra for any SOLPS emissivity array (n_cells, 3, bins):
S_det = apply_mueller_transfer_operator(G, solps_emissivities)
```

---

## 6. Further Documentation

- Core Raysect Stokes primitives, pBRDFs, and observers: see `README_stokes_transport.md` in `raysect`.
- CHERAB Zeeman/MSE models, GPU Stokes kernels, and polarimetry tools: see `README_stokes_transport.md` in `cherab-core`.
- Full physics derivation, V&V gates, and SPARC reflection analysis: see `polarization_transport_plan.md` in `cherab-raytracing-docs`.
