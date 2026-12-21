# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `1.2.x` (`main`) | Yes |
| `< 1.2.0` | No |

## Security & Provenance Scope

- **Artifact integrity:** `scripts/verify_all.py` validates canonical SHA-256 digests across all JSON hardware benchmarks in `results/` and checks that linked Lean certificates never rely on non-constructive `Classical.choice` axioms.
- **Safe deserialization:** All result loaders parse strict UTF-8 JSON (`json.loads`) rather than `pickle` or arbitrary `torch.load` checkpoints.
- **CI supply-chain hygiene:** Dependencies are locked in `uv.lock` (`uv sync --frozen`), PR dependency diffs are audited via `actions/dependency-review-action`, and workflows are audited with `zizmor`.

## Reporting a Vulnerability

Please report security or provenance-bypass issues privately:

1. Use **GitHub Private Vulnerability Reporting** (`Security -> Report a vulnerability`) on `Scientia-finita/physics`, or
2. Email **`sicimzuhal@gmail.com`** with reproduction steps and affected versions.

Reports receive an acknowledgment within 72 hours.
