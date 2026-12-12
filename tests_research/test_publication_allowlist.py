"""Publication inventory rejects unapproved payloads independently of ignore rules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.verify_allowlist import (
    MANIFEST,
    allowed_path,
    validate_manifest,
    verify_directory,
)


def file_case(root: Path) -> Path:
    (root / "release").mkdir()
    path = root / "README.md"
    path.write_text("artificial release fixture")
    record = {
        "schema_version": 1,
        "files": [
            {"path": MANIFEST, "sha256": None},
            {
                "path": "README.md",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            },
        ],
    }
    (root / MANIFEST).write_text(json.dumps(record))
    return path


@pytest.mark.parametrize(
    "path",
    [
        "../secret",
        "/private/secret",
        ".",
        "./README.md",
        "data/raw/bars.json",
        "initial/vendor.py",
        "vendor/library.py",
        "bars.parquet",
        "market.csv",
        ".env",
        ".env.production",
        "release/provider-payload.json",
        ".git/config",
    ],
)
def test_forbidden_publication_paths_cannot_be_added_to_allowlist(path):
    assert not allowed_path(path)


def test_inventory_checks_real_bytes_and_does_not_allow_unlisted_source(tmp_path):
    path = file_case(tmp_path)
    assert verify_directory(tmp_path) == 2
    path.write_text("changed source bytes")
    with pytest.raises(ValueError, match="bytes"):
        verify_directory(tmp_path)
    path.write_text("artificial release fixture")
    extra = tmp_path / "private.json"
    extra.write_text('{"not":"approved"}')
    with pytest.raises(ValueError, match="unlisted"):
        verify_directory(tmp_path)


def test_inventory_refuses_symlink_even_when_name_and_contents_match(tmp_path):
    path = file_case(tmp_path)
    target = tmp_path / "runtime-target"
    target.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(target)
    with pytest.raises(ValueError, match="regular"):
        verify_directory(tmp_path)


def test_self_hash_and_duplicate_manifest_entries_fail_closed():
    with pytest.raises(ValueError, match="duplicate"):
        validate_manifest(
            {
                "schema_version": 1,
                "files": [
                    {"path": MANIFEST, "sha256": None},
                    {"path": MANIFEST, "sha256": None},
                ],
            }
        )
    with pytest.raises(ValueError, match="self"):
        validate_manifest(
            {"schema_version": 1, "files": [{"path": MANIFEST, "sha256": "0" * 64}]}
        )


def test_package_data_namespace_is_not_a_runtime_data_ignore(tmp_path):
    file_case(tmp_path)
    source = tmp_path / "trade_hub" / "data"
    source.mkdir(parents=True)
    (source / "unlisted.py").write_text(
        "# maintained package module requires explicit approval\n"
    )
    with pytest.raises(ValueError, match="unlisted"):
        verify_directory(tmp_path)
