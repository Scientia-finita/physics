# Changelog

All notable changes to `Scientia-finita/physics` are documented in this file.

## [1.2.0] - 2026-12-21

### Added
- Added `NOTICE`, `ARCHITECTURE.md`, `SECURITY.md`, `CHANGELOG.md`, `.github/pull_request_template.md`, and `scripts/check_spdx.py`.
- Enforced two-line `Apache-2.0` SPDX headers across all Python packages, scripts, and tests, and added `zizmor` workflow auditing in `.github/workflows/ci.yml`.
- Documented integration with `vericore`, `invaria`, and `physdeck` (`v1.2.0`).

### Changed
- Unified license from `MIT` to `Apache-2.0` across `LICENSE`, root and member `pyproject.toml` files, `CITATION.cff`, and `.zenodo.json`.
- Split `thermal_scaling.py` into `thermal_fvm.py` (1D Robin analytical series and enthalpy-conserving Crank-Nicolson finite-volume solver) and `thermal_scaling.py` (dimensional vs Buckingham-Pi surrogates and `int8` monotonicity audits) so all source files stay under 660 lines.
- Focused documentation and metadata on canon numerical physics: shifted-coordinate `float32` stencils, mixed-precision Krylov defect correction, rational Buckingham-Pi surrogates, and finite-bit coronagraph wave optics.

## [1.0.1] - 2026-12-10

### Added
- Added cross-architecture GPU profiles across `NVIDIA L4 24GB` (`sm_89`), `Tesla T4 16GB` (`sm_75`), and `RTX 3050` (`sm_86`) with SHA-256 provenance verification (`scripts/verify_all.py`).
