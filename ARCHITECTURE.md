# Architecture (`Scientia-finita/physics`)

## Overview

`Scientia-finita/physics` is structured as a two-layer `uv` Python 3.13 workspace with compile-time and CI architectural boundaries enforced by `import-linter`, `mypy --strict`, `ruff`, and `vulture`.

## Workspace Layering

```text
packages/finitum-core/          (Zero third-party dependencies; forbids numpy/torch/jax/warp/scipy)
  ├── units.py                  (Exact `fractions.Fraction` 7-row SI Gauss-Jordan RREF Buckingham-Pi)
  ├── ieee754.py                (Exact dyadic IEEE-754 binary16/binary32/binary64 ULP & Landauer bounds)
  └── provenance.py             (Canonical SHA-256 JSON envelope generator and Lean certificate binder)
        ▲
        │  (enforced by `[[tool.importlinter.contracts]]` layers + forbidden modules)
        │
packages/finitum-numerics/      (NumPy core + lazy optional CUDA/PyTorch hardware profiling)
  ├── precision_dynamics.py     (288 K & 2.725 K float32 stagnation, shifted stencils, 1-sweep Krylov CG)
  ├── thermal_fvm.py            (1D Robin analytical series & enthalpy-conserving Crank-Nicolson FVM)
  ├── thermal_scaling.py        (Raw dimensional vs Buckingham-Pi OOD surrogates & int8 Second-Law audit)
  ├── wave_optics.py            (Parseval-conserving Angular Spectrum & quantized coronagraph masks)
  ├── degradation_and_circuits.py (NASA PCoE survival-free Li-ion RUL & commuting quantum circuit pass)
  └── gpu_bench.py              (Lazy CUDA/CPU precision and memory-hierarchy benchmark harness)
```

## Verification Pipeline

1. **Static Architectural Contracts:** `uv run lint-imports` verifies that `finitum_core` never imports array or GPU frameworks and that `finitum_numerics` layers cleanly above `finitum_core`.
2. **Cryptographic Artifact Verification (`scripts/verify_all.py`):** Every JSON profile in `results/` (`numerics_physics.json`, `l4_24gb_gpu_profile.json`, `t4_16gb_gpu_profile.json`, `rtx3050_gpu_profile.json`) carries a canonical `payload_sha256` digest and `lean_certificates` metadata rejecting `uses_classical_choice: true`.
3. **Cross-Suite Integration (`v1.2.0`):** Hardware profiles in `results/` synchronize directly into `Scientia-finita.github.io/public/artifacts/`, while the underlying numerical checks power `invaria` (`v1.2.0`) and interactive WebGPU visualizations in `physdeck` (`v1.2.0`).
