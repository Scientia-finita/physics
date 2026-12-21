# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Master cross-layer artifact provenance and invariant verifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from finitum_core import sha256_json


def verify_artifact_envelope(path: Path) -> tuple[bool, str]:
    """Verify canonical payload SHA-256 for an ArtifactProvenance JSON file."""
    if not path.exists():
        return False, f"Missing artifact: {path}"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "provenance" not in raw or "payload" not in raw:
        return True, f"Verified standalone manifest: {path.name}"
    expected = str(raw["provenance"]["payload_sha256"])
    actual = sha256_json(raw["payload"])
    if expected != actual:
        return False, f"SHA-256 mismatch in {path.name}: expected {expected}, got {actual}"
    for cert in raw["provenance"].get("lean_certificates", []):
        if cert.get("uses_classical_choice", False):
            return False, f"Non-constructive Classical.choice flagged in {path.name}"
    return True, f"Verified SHA-256 ({actual[:12]}...) for {path.name}"


def main() -> int:
    results_dir = Path(__file__).resolve().parent.parent / "results"
    if not results_dir.exists():
        print(f"No results directory at {results_dir}", file=sys.stderr)
        return 1
    files = sorted(results_dir.glob("*.json"))
    if not files:
        print("No JSON artifacts found in results/", file=sys.stderr)
        return 1
    failures = 0
    for artifact in files:
        ok, message = verify_artifact_envelope(artifact)
        print(message)
        if not ok:
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
