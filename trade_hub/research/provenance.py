"""Durable experiment plans and explicit success/failure receipts."""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd


def package_source_hash(root: Path | None = None) -> str:
    """SHA-256 over relative paths and contents of every maintained package module.

    Scope v2 includes nested research and data modules; old root-only research
    hashes remain valid historical receipts under their original narrower scope.
    """
    root = Path(__file__).parents[1] if root is None else root
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@contextmanager
def experiment_record(output: Path, manifest: Mapping[str, object]) -> Iterator[None]:
    """Create a new evidence directory before executing any simulation.

    Preserve the planned inputs/configuration and exception type on failure.
    Exception messages are deliberately excluded because they can contain data
    or credentials. The original exception still propagates to the caller.
    """
    output.mkdir(parents=True, exist_ok=False)
    path = output / "manifest.json"
    record = {
        **manifest,
        "package_source_sha256_v2": package_source_hash(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "status": "running",
        "started_at_utc": datetime.now(UTC).isoformat(),
    }

    def write() -> None:
        # Replace a small complete JSON file atomically within the same directory.
        temporary = output / ".manifest.tmp"
        temporary.write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(path)

    write()
    try:
        yield
    except BaseException as exc:
        record.update(
            status="failed",
            error_type=type(exc).__name__,
            finished_at_utc=datetime.now(UTC).isoformat(),
        )
        write()
        raise
    else:
        record.update(status="complete", finished_at_utc=datetime.now(UTC).isoformat())
        write()
