# Contributing to `Scientia-finita/physics`

Thank you for contributing to `scientia-finita-physics` (`finitum-core` and `finitum-numerics`). Bug reports, numerical edge cases, and reproducible GPU profiles are welcome.

## Local Development Setup

Requires Python `>= 3.13` and [`uv`](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/Scientia-finita/physics.git
cd physics
uv sync --frozen
```

## Quality Gates Before Submitting a Pull Request

Every pull request must pass all checks below:

```sh
uv run ruff check
uv run ruff format --check
uv run mypy packages scripts tests
uv run vulture
uv run lint-imports
uv run pytest
uv run python scripts/verify_all.py
uv run python scripts/check_spdx.py
```

## Mandatory Standards

1. **Layer separation:** `finitum_core` must remain pure Python standard library (`0` external dependencies). Keep array and GPU routines inside `finitum_numerics` or `scripts/`.
2. **Modularity (< 700 lines):** Keep individual `.py` modules under 700 lines and functions within the `ruff` McCabe complexity limit (`max-complexity = 10`).
3. **SPDX and LF hygiene:** Every `.py` file must begin with the two-line `Apache-2.0` copyright and SPDX header and use LF (`\n`) line endings.
4. **Provenance integrity:** Do not hand-edit numeric fields inside `results/*.json`; regenerate artifacts through deterministic scripts so `scripts/verify_all.py` confirms exact SHA-256 payload digests.
