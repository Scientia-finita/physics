# Contributing to Scientia Finita Physics

Thank you for your interest in contributing to `scientia-finita-physics` (`finitum-core` and `finitum-numerics`). We welcome bug reports, reproducible hardware benchmarks, numerical precision test cases, and pull requests.

## Setting Up a Local Development Environment

This repository uses [`uv`](https://docs.astral.sh/uv/) with Python 3.13+.

```bash
git clone https://github.com/Scientia-finita/physics.git
cd physics
uv sync
```

## Running Tests and Quality Gates

Every pull request must pass the full automated verification suite before merge:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict packages scripts tests
uv run vulture packages scripts --min-confidence 80
uv run lint-imports
uv run pytest
uv run python scripts/verify_all.py
```

## Reporting Issues

Please open an issue on [GitHub Issues](https://github.com/Scientia-finita/physics/issues) including:
1. Your operating system, Python version, and GPU/CPU model (if reporting a numerical or performance discrepancy).
2. Minimal steps or a self-contained snippet reproducing the behavior.
3. Expected invariant vs. observed output.

## Pull Request Guidelines

- Keep `finitum-core` purely algebraic and dependency-free beyond the Python standard library (`fractions`, `dataclasses`, `typing`).
- Never weaken numerical assertions or error tolerances to hide precision drift; document exact IEEE-754 bounds instead.
- If generative AI tools assist in drafting code or tests, disclose their usage in the PR description and verify all claims deterministically.

## License

By contributing to this repository, you agree that your contributions will be licensed under the [MIT License](LICENSE).
