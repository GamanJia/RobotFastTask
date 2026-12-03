#!/usr/bin/env python3
"""Check extracted package integrity using Python's standard library."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
manifest = json.loads((root / "MANIFEST.json").read_text())
errors = []
for item in manifest["files"]:
    path = root / item["path"]
    if not path.is_file():
        errors.append("MISSING " + item["path"])
        continue
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    if path.stat().st_size != item["bytes"] or h.hexdigest() != item["sha256"]:
        errors.append("CHANGED " + item["path"])
if errors:
    print("\n".join(errors))
    sys.exit(1)
print("OK: verified", len(manifest["files"]), "package files")
