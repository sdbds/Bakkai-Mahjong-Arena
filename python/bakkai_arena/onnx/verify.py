"""Verify all deployed ONNX graph and weight files against a trusted manifest (pure stdlib)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def verify_bundle(manifest_path: Path | str) -> int:
    """Verify local path safety, file sizes, and SHA-256 digests for every file in a bundle manifest."""
    path = Path(manifest_path)
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    files = []
    if spec.get("shared_index"):
        files.append(spec["shared_index"])
    if spec.get("reader"):
        files.append(spec["reader"])
    for aux_entry in (spec.get("aux") or {}).values():
        if aux_entry is not None:
            files.append(aux_entry)
    for model in spec["models"]:
        files.append(model)
        if model.get("patch") is not None:
            files.append(model["patch"])
    root = path.parent.resolve()
    for entry in files:
        name = entry["file"]
        if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Expected a local filename: {name}")
        data = (root / name).resolve()
        try:
            data.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Bundle file escapes manifest directory: {name}") from exc
        if data.stat().st_size != entry["size_bytes"]:
            raise ValueError(f"{name}: unexpected size")
        with data.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"{name}: SHA-256 mismatch")
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", default="manifest.json")
    print(f"Verified {verify_bundle(parser.parse_args().manifest)} graph and data files.")
