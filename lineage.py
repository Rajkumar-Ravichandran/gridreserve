"""Verify paired data against its optional local lineage sidecar."""

import hashlib
import json
from pathlib import Path


def verify_paired_csv(path: Path) -> tuple[str, bool]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = path.with_suffix(path.suffix + ".manifest.json")
    if not manifest.exists():
        return digest, False
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("paired_csv_sha256") != digest:
        raise ValueError(f"paired CSV does not match its SHA-256 manifest: {path}")
    return digest, True
