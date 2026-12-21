---
title: "Scientia Finita Physics: Exact Rational Dimensional Scaling, Shifted-Precision Stencils, and Mixed-Precision GPU Solvers"
tags:
  - Python
  - CUDA
  - PyTorch
  - numerical precision
  - dimensional analysis
  - scientific machine learning
  - mixed precision
authors:
  - name: Zuhal Karadavut
    orcid: 0009-0008-0228-3282
    affiliation: 1
  - name: Yücel Numan Karadavut
    affiliation: 1
affiliations:
  - name: Scientia Finita Research Project, Marburg, Germany
    index: 1
date: 2 December 2026
bibliography: paper.bib
---

# Summary

`scientia-finita-physics` (distributed as the modular workspace `finitum-core` and `finitum-numerics`) is an open-source Python and CUDA software library addressing three pervasive numerical failure modes in computational physics and scientific machine learning: floating-point stagnation of small updates around ambient reference states, out-of-domain extrapolation collapse in learned physical surrogates, and discretization phase errors in wave optics and iterative GPU solvers. Rather than treating floating-point registers as exact real numbers or relying on floating-point singular value decomposition (SVD) to infer dimensionless groups, the package pairs exact rational ($\mathbb{Q}$) linear algebra for Buckingham $\Pi$ invariant discovery with coordinate-shifted finite-difference stencils, fixed-step mixed-precision iterative-refinement Conjugate Gradient (CG) solvers, and cancellation-free Angular Spectrum coronagraph propagators. Every empirical benchmark produced by the package is cryptographically hashed (SHA-256) and cross-checked against companion constructive theorems mechanized in Lean 4 (`Scientia-finita/proofs`, archived at Zenodo DOI `10.5281/zenodo.24733979`).

# Statement of need

Engineers deploying GPU-accelerated partial differential equation (PDE) solvers and neural surrogates routinely encounter silent accuracy loss when governing equations derived over $\mathbb{R}$ execute in IEEE-754 `float32` or reduced-precision tensor formats [@Goldberg1991; @Higham2022]. In atmospheric, oceanic, and industrial thermal simulations operating near ambient temperature ($T_0 = 288\text{ K}$), the `float32` unit in the last place is $\operatorname{ulp}(288) = 2^{-15}\text{ K} \approx 30.5\,\mu\text{K}$. Any explicit time-step increment $|\Delta T| < 15.26\,\mu\text{K}$ rounds identically back to $T_0$, creating a stagnation dead-zone that extinguishes weak acoustic or diffusive waves on step 1. Similarly, data-driven surrogates trained directly on raw dimensional inputs (such as wall thickness $s$, thermal diffusivity $\alpha$, heat-transfer coefficient $h$, and elapsed time $t$) fail catastrophically when evaluated on thicker geometries outside their training box, even when the underlying dimensionless Fourier ($\text{Fo} = \alpha t / s^2$) and Biot ($\text{Bi} = h s / k$) numbers lie strictly inside the calibrated regime [@Buckingham1914].

Researchers and practitioners need a lightweight, strictly typed, hardware-verified toolkit that (1) diagnoses and eliminates sub-ulp stagnation via perturbation-coordinate formulations and `float64`/`float32` defect correction, (2) computes exact integer/rational dimensional nullspaces without floating-point rank-threshold heuristics, and (3) measures GPU memory-hierarchy behavior honestly across consumer and datacenter accelerators.

# State of the field

Existing Python ecosystems cover individual pieces of unit tracking or dimensional regression, but leave a structural gap between symbolic unit checking and GPU-verified numerical solvers:

- **Runtime unit libraries (`Pint`, `astropy.units`, `unyt`)** track dimensional compatibility across array operations, yet do not construct exact rational nullspace bases over $\mathbb{Q}^7$ to automatically transform training features and targets into invariant Buckingham $\Pi$ coordinates for surrogate models.
- **Data-driven Buckingham $\Pi$ discovery tools (`BuckiNet`, `PySR`, SVD-based $\Pi$-GANs)** estimate dimensionless exponents via floating-point optimization or SVD tolerance cutoffs [@Bakarji2022], which can introduce spurious fractional exponents when physical exponents are exact rationals. By contrast, `finitum-core` computes Gauss-Jordan reduced row echelon form (RREF) over Python's exact `fractions.Fraction` field, matching the constructive nullspace invariants proved in `Scientia-finita/proofs`.
- **GPU solver frameworks (`CuPy`, `PyTorch`, `NVIDIA Warp`)** expose fast `float32` and `float64` primitives [@Paszke2019], but standard `float32` Krylov solvers stall on offset-dominated states unless paired with mixed-precision residual accumulation and iterative refinement [@Higham2022]. Rather than wrapping an opaque monolithic framework, `scientia-finita-physics` provides self-contained, auditable reference implementations and cross-architecture GPU benchmarks with explicit L2-cache flushing.

# Software design

The repository is organized as a strict `uv` workspace containing two decoupled packages enforced by `import-linter`, `mypy --strict`, `ruff`, and `vulture`:

1. **`finitum-core` (Exact SI Algebra and Rational Buckingham $\Pi$):** Represents physical dimensions as immutable 7-tuples over $\mathbb{Q}^7$ (`L, M, T, I, Theta, N, J`). Given $m$ dimensional variables, `discover_pi_groups` assembles the $7 \times m$ rational exponent matrix and executes exact Gauss-Jordan RREF over `Fraction` with zero tolerance parameters, returning canonical dimensionless $\Pi$ basis vectors.
2. **`finitum-numerics` (Shifted Stencils, Mixed-Precision CG, Thermal Scaling, and Wave Optics):**
   - `precision_dynamics.py` implements both raw absolute-state (`T = T_0 + u`) and perturbation-shifted (`u = T - T_0`) 2D stencils alongside `float64`-residual / `float32`-Krylov iterative refinement (`defect_correction`), contracting $1024 \times 1024$ Poisson/Helmholtz relative error to $2.37 \times 10^{-11}$ at $1.34\times$ to $1.76\times$ speedup over pure `float64` CG.
   - `thermal_fvm.py` and `thermal_scaling.py` pair enthalpy-conserving finite-volume Crank-Nicolson and exact Robin-boundary Fourier series solvers with $\Pi$-invariant surrogate transformations, reducing thicker-wall out-of-domain prediction error from $263.3\%$ (raw dimensional inputs) to $0.035\%$ ($\Pi$-scaled coordinates) with zero Second-Law cooling reversals under `int8` quantization.
   - `wave_optics.py` and `scripts/colab_datacenter_bench.py` verify Parseval-conserving Angular Spectrum coronagraph diffraction ($> 26.4\text{ dB}$ starlight suppression at 8-bit phase quantization) and benchmark GPU memory-hierarchy stencil scaling across Turing (`Tesla T4 16GB`, `sm_75`), Ampere (`RTX 3050`, `sm_86`), and Ada Lovelace (`NVIDIA L4 24GB`, `sm_89`), isolating Ada's $48\text{ MB}$ L2 cache transition ($8.33\text{ Gsites/s}$ at $1024^2$ inside L2 vs $1.75\text{ Gsites/s}$ at $4096^2$ in GDDR6 DRAM).

# Research impact statement

`scientia-finita-physics` anchors the numerical pillar of the open-source *Scientia Finita* research suite (`10.5281/zenodo.24733979`), powering its interactive bilingual WebGPU observatory (`https://scientia-finita.github.io`) and reproducible Hugging Face benchmark dataset (`ZuhalSicim/scientia-finita`). The mixed-precision iterative-refinement design validated in this package also directly informed an upstream contribution adding fixed-step `float32` iterative refinement to `KrylovSolve` in `NVIDIA/warp` (`#2485`), demonstrating immediate utility for production GPU simulation libraries.

# AI usage disclosure

Generative AI coding assistants (Claude Code and Google Antigravity) were used under close human direction to accelerate boilerplate scaffolding, TypeScript/CUDA benchmark harness formatting, documentation drafting, and test-case enumeration. All mathematical formulations, physical invariants, exact rational Buckingham $\Pi$ algorithms, mixed-precision defect-correction schemes, and hardware benchmark interpretations were specified, audited, and verified by the authors against deterministic unit tests (`pytest`), strict static analysis (`mypy --strict`), constructive Lean 4.36.0 proofs (`0 sorry`), and live executions on physical Turing, Ampere, and Ada GPUs.

# Acknowledgements

We thank the maintainers of Lean 4, PyTorch, and SciPy for open-source infrastructure supporting reproducible numerical verification.

# References
