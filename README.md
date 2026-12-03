# Cherab SOLPS

Cherab add-on module for SOLPS simulations.

This module enables the creation of Cherab plasma objects from SOLPS simulations.
Several SOLPS output formats are supported.
Please see the examples in the [demos](demos) directory for an illustration of how to use the module.

## Installation

It is recommended to install Cherab in a [virtual environment](https://docs.python.org/3/tutorial/venv.html)
or conda/mamba environment (Python >= 3.9, Linux or macOS, CMake >= 3.24):

```bash
python3 -m venv ~/venvs/cherab-venv
source ~/venvs/cherab-venv/bin/activate
```

### Installing This Branch

This `feature/polarized-stokes-transport` branch depends on the matching
`feature/polarized-stokes-transport` branches of `raysect` and `cherab-core`
(which provide CPU ray-tracing optimizations and Apple Metal / NVIDIA CUDA GPU
acceleration used by the Generomak demos):

```bash
pip install "git+https://github.com/gronchi/cherab-solps.git@feature/polarized-stokes-transport"
```

*(Upstream stable releases without these branch features remain available via
`pip install cherab-solps`.)*

## Building from source

### Developers

Clone this repository on the `feature/polarized-stokes-transport` branch, install
its build/runtime dependencies (including the matching `raysect` and
`cherab-core` branches), and install in editable mode with automatic Cython
rebuilds enabled via `scikit-build-core`:

```bash
git clone -b feature/polarized-stokes-transport https://github.com/gronchi/cherab-solps.git
cd cherab-solps
pip install -r requirements.txt
pip install --no-build-isolation --config-settings=editable.rebuild=true -e .
```

If you are developing against local checkouts of `raysect` and `cherab-core`,
install those first into the same environment (`pip install --no-build-isolation -e .`)
and then run `pip install --no-build-isolation --no-deps --config-settings=editable.rebuild=true -e .`
in `cherab-solps`.

When modifying Cython files, `scikit-build-core` automatically rebuilds the
changed modules the next time Python imports them.

Pure Python files are automatically included in the distribution as long as they
are tracked by Git. If you add new Cython files, add or update a `CMakeLists.txt`
file in the same directory so the modules are built and packaged, and re-run the
editable `pip install` command above.

The Generomak scripts in [`demos/`](demos) automatically use
`cherab.core.gpu.GPUEngine` when Apple Metal (macOS) or NVIDIA CUDA (Linux) is
available, falling back to CPU `MulticoreEngine` otherwise.

#### Profiling

It is possible to turn on profiling and line tracing support in the Cython extensions, which may be useful for performance optimisation.
These features do incur a performance overhead so they are disabled by default.

To enable function-level profiling after installing the project in editable mode (see above), reinstall it with the following `pip` command:

```
pip install --no-build-isolation --config-settings=editable.rebuild=true --config-settings=cmake.define.profile=ON -e <path-to-cherab-solps>
```

To enable line-by-line profiling, use:

```
pip install --no-build-isolation --config-settings=editable.rebuild=true --config-settings=cmake.define.line-profile=ON -e <path-to-cherab-solps>
```

**Important:** the profile and line-profile settings will persist across subsequent (manual or automatic) rebuilds until they are turned off by running `pip install` with the corresponding definition set to `OFF`.
