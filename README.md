# physics: Shifted-Precision Stencils, Rational Scaling & Wave Optics

[![ci](https://github.com/Scientia-finita/physics/actions/workflows/ci.yml/badge.svg)](https://github.com/Scientia-finita/physics/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733979.svg)](https://doi.org/10.5281/zenodo.24733979)

`Scientia-finita/physics` (`finitum-core` and `finitum-numerics`) diagnoses and repairs finite-precision and dimensional-scaling failures across GPU stencils, implicit Krylov PDE solvers, neural thermal surrogates, and diffractive wave optics. It combines exact rational ($\mathbb{Q}^7$) Gauss-Jordan Buckingham-$\Pi$ algebra (`0` SVD rounding error) with perturbation-shifted `float32` stencils, 1-sweep mixed-precision Conjugate Gradient defect correction (`2.37e-11` relative error), enthalpy-conserving solidification benchmarks, and Parseval-conserving Angular Spectrum coronagraphs verified across NVIDIA Turing, Ampere, and Ada GPUs.

- **Interactive 60 FPS WebGPU Precision & Scaling Labs:** [https://scientia-finita.github.io/#exp-2](https://scientia-finita.github.io/#exp-2)
- **Live Browser Replay (`physdeck v1.2.0`):** [Float32 Stagnation Deck](https://zuhalsicimkaradavut.com/physdeck/#deck=float32-fleet&seed=42) · [Fraunhofer Wave Optics Deck](https://zuhalsicimkaradavut.com/physdeck/#deck=wave-tomography&seed=42)
- **Companion Lean 4.36.0 Proofs:** [Scientia-finita/proofs](https://github.com/Scientia-finita/proofs) · **Author:** [Zuhal Karadavut](https://zuhalsicimkaradavut.com) · **License:** `Apache-2.0`

---

## Where Teams Use This & Connection to `vericore`, `invaria`, and `physdeck` (`v1.2.0`)

Scientific ML, climate/fluid simulation, optical imaging, and battery-modeling teams use `Scientia-finita/physics` whenever `float32` state buffers swallow small perturbations, quantized surrogates violate monotonicity or energy balance, or out-of-box geometry changes break raw-unit regressions. Within the unified `v1.2.0` verification triangle:

- **[`invaria` (`v1.2.0`)](https://github.com/zuhalsicim/invaria)** ([live Pyodide studio](https://zuhalsicimkaradavut.com/invaria/)) packages the numerical detectors proven here directly as drop-in Python Array API, PyTorch, JAX, and NVIDIA Warp checks: `precision.float32_stagnation`, `precision.krylov_defect`, `physics.thermal_conservation`, `physics.degradation_window_drift`, and `optics.nyquist_propagation`.
- **[`vericore` (`v1.2.0`)](https://github.com/zuhalsicim/vericore)** ([live WASM studio](https://zuhalsicimkaradavut.com/vericore/)) mechanizes the companion `Finitum/Precision`, `Finitum/Scaling`, `Finitum/Landauer`, and `Finitum/Operators` theorems in Lean 4.36.0 alongside zero-unsafe Rust commuting circuit cancellation (`vericore-circuit`, corresponding to `degradation_and_circuits.py` and upstream `Qiskit/qiskit#17753`).
- **[`physdeck` (`v1.2.0`)](https://github.com/zuhalsicim/physdeck)** and **[`scientia-finita.github.io`](https://scientia-finita.github.io/)** run interactive 60 FPS WebGPU `.wgsl` counterparts of the `288 K` shifted-coordinate thermal/acoustic wave stencil, rational Buckingham-$\Pi$ thick-wall cooling curve, and finite-bit coronagraph phase mask.

---

## Four Physical Failure Modes Caught and Repaired

1. **Sub-ULP Stagnation & Mixed-Precision Krylov Defect Correction (`precision_dynamics.py`):**
   Adding a `10 µK` ripple directly to `288 K` room air (or a `27 µK` fluctuation to the `2.725 K` CMB) in `float32` falls inside the `1/65,536 K` (`15.26 µK`) half-ULP deadzone, erasing **`83.9%` to `100.0%`** of the physical perturbation on step 1. Shifting to perturbation coordinates (`u = T - 288 K`) or running **1-sweep `float64`-residual / `float32`-CG defect correction** restores **`2.37e-11` relative $L_2$ error** on $1024 \times 1024$ implicit Helmholtz solves (`1.34x` to `1.76x` faster than `float64`) while exposing Ada Lovelace's `48 MB` L2 cache boundary (`8.33 Gsites/s` at $1024^2$ inside L2 vs `1.75 Gsites/s` at $4096^2$ in GDDR6 DRAM).
2. **Out-of-Domain Wall-Cooling Extrapolation & `int8` Second-Law Reversals (`thermal_fvm.py`, `thermal_scaling.py`):**
   A ridge-MLP surrogate trained on `1..3 mm` cooling walls in raw millimetres and seconds diverges to **`263.3%` MAPE** on `5..8 mm` thick walls, and symmetric `int8` quantization introduces **4 strict Second-Law cooling reversals** ($\partial t_{\text{cool}} / \partial T_{\text{mould}} < 0$). Transforming inputs and targets through exact rational ($\mathbb{Q}$) Buckingham-$\Pi$ groups ($\text{Bi}, \Theta_{\text{eject}} \mapsto \text{Fo} = \alpha t / s^2$) reduces thick-wall error to **`0.0346%` MAPE** with **`0` Second-Law violations**.
3. **Finite-Bit Coronagraph Wavefront Diffraction (`wave_optics.py`):**
   Cancellation-free Angular Spectrum propagation conserves discrete Parseval optical energy to **`4.44e-16`** and synthesizes a vortex/pupil phase mask suppressing on-axis starlight by **`> 26.4 dB`** at `8-bit` lithography resolution, quantifying contrast loss down to `4-bit` (`23.1 dB`) and `2-bit` (`14.3 dB`).
4. **Survival-Free Battery RUL & Commuting Quantum Circuit Cancellation (`degradation_and_circuits.py`):**
   - Across NASA PCoE Li-ion cells (`B0005`, `B0006`, `B0007`, `B0018`) audited strictly at cycle 50 without future-leakage filtering, trailing-window Theil-Sen regression achieves **`8.75` cycles MAE** vs **`58.25` cycles MAE** for whole-history OLS.
   - Commutation-aware self-inverse gate cancellation preserves exact unitary operator equivalence to **`2.22e-16`**.

---

## Cross-Architecture GPU Benchmarks (`CUDA 13.0`, SHA-256 Verified)

Every figure below is cryptographically verified by `scripts/verify_all.py` against [`results/numerics_physics.json`](results/numerics_physics.json), [`results/l4_24gb_gpu_profile.json`](results/l4_24gb_gpu_profile.json), [`results/t4_16gb_gpu_profile.json`](results/t4_16gb_gpu_profile.json), and [`results/rtx3050_gpu_profile.json`](results/rtx3050_gpu_profile.json).

| GPU Hardware | Arch / Compute | VRAM / L2 Cache | $1024^2$ Shifted `fp32` (`Speedup`) | $4096^2$ DRAM Shifted `fp32` | $1024^2$ 1-Sweep CG Error (`Speedup`) | Artifact SHA-256 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **`NVIDIA L4`** | Ada `sm_89` | `24 GB` / `48 MB` | **`8.33 Gsites/s`** (`2.47x`) | **`1.75 Gsites/s`** (`1.98x`) | **`2.37e-11`** (`1.34x`) | `78e94ab0f637...` |
| **`Tesla T4`** | Turing `sm_75` | `16 GB` / `4 MB` | **`1.61 Gsites/s`** (`1.84x`) | **`1.76 Gsites/s`** (`2.00x`) | **`2.38e-11`** (`1.76x`) | `8859f676b6f3...` |
| **`RTX 3050`** | Ampere `sm_86` | `4 GB` / `1.5 MB` | **`2.06 Gsites/s`** (`1.90x`) | N/A (`4 GB` VRAM cap) | **`1.40e-10`** (`512^2`, `1.67x`) | `db013991b208...` |

---

## How It Compares to Existing Scientific Python Libraries

| Capability | Unit Libraries (`Pint`, `astropy.units`) | Data-Driven $\Pi$-Nets / Float SVD | Standard GPU Array Suites (`PyTorch`, `CuPy`) | `Scientia-finita/physics` |
| :--- | :--- | :--- | :--- | :--- |
| **Buckingham-$\Pi$ Nullspace** | Runtime unit arithmetic only | Float SVD tolerances (`1e-5` rank heuristics) | Not provided | **Exact `fractions.Fraction` Gauss-Jordan RREF over $\mathbb{Q}^7$ (`0` drift)** |
| **Offset `float32` Stagnation** | Not modeled | Not modeled | Silent rounding to baseline $T_0$ | **Exact dyadic deadzone audit + shifted stencil & 1-sweep CG defect repair** |
| **Surrogate Physical Audit** | Unit mismatch exceptions | Scalar validation MSE/MAPE | Tensor kernels only | **OOD thick-wall scaling + `int8` Second-Law monotonicity & enthalpy checks** |
| **Architecture Isolation** | Single package | Research scripts | Framework-coupled | **`import-linter` enforced zero-NumPy `finitum-core` + SHA-256 artifacts** |

---

## Quickstart: Reproduce Locally

Requires Python `>= 3.13` and [`uv`](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run ruff check
uv run ruff format --check
uv run mypy packages scripts tests
uv run vulture
uv run lint-imports
uv run pytest
uv run python scripts/verify_all.py
uv run python scripts/check_spdx.py
```

---

## Scope and Limits

- **Linear and weakly nonlinear parabolic/elliptic regimes:** Perturbation-coordinate shifting (`u = T - T_0`) removes baseline cancellation cleanly for linear Laplacian/Helmholtz operators and smooth state offsets; strongly nonlinear shocks with multi-order background jumps require local cell-centered flux reconstruction or full `float64` accumulation.
- **1D symmetric slab solidification:** `thermal_fvm.py` models symmetric 1D planar heat conduction and smooth Gaussian latent-heat enthalpy release with Robin convective boundaries rather than 3D mold-filling advection or anisotropic fiber warpage.
- **Scalar paraxial/Angular-Spectrum diffraction:** `wave_optics.py` models monochromatic scalar wave propagation and quantized phase masks without full vectorial Maxwell polarization coupling at sub-wavelength feature pitches.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE), [CITATION.cff](CITATION.cff), and [paper/paper.md](paper/paper.md) for attribution and archival metadata.
