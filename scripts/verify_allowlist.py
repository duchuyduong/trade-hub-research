"""Verify exact approved source payloads without importing market data or old history."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess  # nosec B404
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST = "release/allowlist.json"
IGNORED = {
    ".git",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".hypothesis",
    "__pycache__",
    "build",
    "dist",
    "results",
    "artifacts",
    "data",
    "htmlcov",
}
ROOT_RUNTIME = {"build", "dist", "results", "artifacts", "data", "htmlcov"}


def runtime_path(path: PurePosixPath) -> bool:
    """Ignore runtime roots, never a maintained namespace such as trade_hub/data."""
    return bool(path.parts) and (
        path.parts[0] in ROOT_RUNTIME
        or any(
            part in (IGNORED - ROOT_RUNTIME) or part.endswith(".egg-info")
            for part in path.parts
        )
    )


JSON_METADATA = {
    MANIFEST,
    "release/source-provenance.json",
    "release/dependency-licenses.json",
    "release/blocked-primary.json",
}


def git(root: Path, *arguments: str) -> bytes:
    """Fixed executable, argument arrays and no shell; only read-only operations."""
    return subprocess.check_output(  # nosec B603, B607
        ["git", "-C", str(root), *arguments], stderr=subprocess.DEVNULL
    )


def allowed_path(name: str) -> bool:
    """Refuse raw/runtime/vendored classes even if someone adds them to an inventory."""
    path = PurePosixPath(name)
    if not path.parts or path.as_posix() != name:
        return False
    if path.is_absolute() or ".." in path.parts or not name or "\\" in name:
        return False
    if path.parts[0] in IGNORED | {"initial", "vendor", "backtrader"}:
        return False
    if path.name.startswith(".env"):
        return name == ".env.example"
    if path.suffix.lower() in {
        ".parquet",
        ".arrow",
        ".feather",
        ".csv",
        ".zip",
        ".gz",
        ".pdf",
        ".png",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".pyc",
        ".pem",
        ".key",
    }:
        return False
    if path.suffix == ".json" and name not in JSON_METADATA:
        return False
    return not any(
        part in {".git", "__pycache__", "node_modules"} for part in path.parts
    )


def validate_manifest(record: dict[str, Any]) -> dict[str, str | None]:
    """Require individually named files; only the inventory's self-hash is omitted."""
    if record.get("schema_version") != 1:
        raise ValueError("unsupported allowlist schema")
    entries: dict[str, str | None] = {}
    for item in record["files"]:
        name, digest = item["path"], item["sha256"]
        if name in entries or not allowed_path(name):
            raise ValueError("duplicate or forbidden publication path")
        if name == MANIFEST:
            if digest is not None:
                raise ValueError(
                    "self manifest is bound externally and by Git, not its own hash"
                )
        elif (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("exact SHA-256 required")
        entries[name] = digest
    if MANIFEST not in entries:
        raise ValueError("manifest must list itself explicitly")
    return entries


def verify_directory(root: Path) -> int:
    """Check actual regular files, rejecting unlisted source payloads and symlinks."""
    entries = validate_manifest(json.loads((root / MANIFEST).read_text()))
    for name, expected in entries.items():
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("allowlisted file missing or not regular")
        if (
            expected is not None
            and hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("allowlisted bytes differ")
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if runtime_path(PurePosixPath(relative.as_posix())):
            continue
        if path.name.startswith(".coverage") or path.name == "results-tests.xml":
            continue
        if path.is_symlink() or (path.is_file() and relative.as_posix() not in entries):
            raise ValueError("unlisted source payload or symlink")
    return len(entries)


def verify_tree(root: Path, ref: str) -> int:
    """Check committed bytes independently of the working tree and ignore rules."""
    record = json.loads(git(root, "show", f"{ref}:{MANIFEST}"))
    entries = validate_manifest(record)
    blobs = {}
    for row in git(root, "ls-tree", "-r", "-z", ref).split(b"\0"):
        if not row:
            continue
        metadata, raw_name = row.split(b"\t", 1)
        mode, kind, digest = metadata.split()
        if mode not in (b"100644", b"100755") or kind != b"blob":
            raise ValueError("nonregular Git object or submodule")
        blobs[raw_name.decode()] = digest.decode()
    if set(entries) != set(blobs):
        raise ValueError("committed file set differs from exact allowlist")
    for name, expected in entries.items():
        if (
            expected is not None
            and hashlib.sha256(git(root, "cat-file", "blob", blobs[name])).hexdigest()
            != expected
        ):
            raise ValueError("committed bytes differ from approved inventory")
    return len(entries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--filesystem-only",
        action="store_true",
        help="pre-commit candidate review; makes no history claim",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="verify every commit's own inventory and fresh-root invariants",
    )
    args = parser.parse_args()
    root = Path.cwd()
    count = verify_directory(root)
    commits = []
    if not args.filesystem_only:
        commits = (
            git(root, "rev-list", "--all").decode().splitlines()
            if args.history
            else ["HEAD"]
        )
        if git(root, "rev-parse", "--is-shallow-repository").strip() != b"false":
            raise ValueError("full new history required")
        if (
            os.environ.get("GIT_ALTERNATE_OBJECT_DIRECTORIES")
            or (root / ".git/objects/info/alternates").exists()
        ):
            raise ValueError("external object alternates forbidden")
        provenance = json.loads((root / "release/source-provenance.json").read_text())
        old = provenance["source_commit"]
        original = subprocess.run(  # nosec B603, B607
            ["git", "-C", str(root), "cat-file", "-e", old + "^{commit}"],
            capture_output=True,
            check=False,
        )
        if original.returncode == 0:
            raise ValueError("original commit object must not exist here")
        roots = git(root, "rev-list", "--max-parents=0", "--all").decode().splitlines()
        if len(roots) != 1:
            raise ValueError("exactly one fresh root required")
        for ref in commits:
            verify_tree(root, ref)
    if args.filesystem_only:
        print(
            f"Verified {count} individually allowlisted files; history not checked in pre-commit mode."
        )
    else:
        print(
            f"Verified {count} files and {len(commits)} new-history trees; source commit absent, one fresh root, no alternates."
        )


if __name__ == "__main__":
    main()
