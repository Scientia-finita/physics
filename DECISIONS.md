# Architecture Decisions (`Scientia-finita/physics`)

## 1. Exact Spectral & Analytical Oracles for Every Numerical Solver

Every PDE and wave-propagation solver is tested against an independent mathematical oracle: 2D periodic stencils and Helmholtz CG against exact discrete Fourier eigenvalues (`< 1e-10`), 1D solidification against exact Robin-boundary Fourier series (`0.0174%` MAPE) and enthalpy conservation (`1.82e-8`), and Angular Spectrum diffraction against Parseval unitarity (`4.44e-16`).

## 2. Portable `NumPy` Core With Lazy `CUDA` Benchmarking

Core physics modules depend only on `numpy` and `finitum_core` so every CI push verifies mathematical invariants in seconds on CPU runners, while `gpu_bench.py` and `scripts/cloud_bench.py` lazily bind `torch.cuda` on consumer (`RTX 3050 sm_86`) and datacenter (`L4 sm_89`, `A100 sm_80`) GPUs.
