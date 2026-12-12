"""Conservative Git publication gate: flag risky paths and literal credentials.

No detected value is printed. This is a project-specific check, not a complete
secret scanner or a data-rights review. Run on a full clone, not a shallow CI
checkout, for history coverage. The original private repo is expected to fail.
"""

from __future__ import annotations

import argparse
import re

# Only read-only Git subprocesses, never history contents.
import subprocess  # nosec B404
from collections.abc import Iterator

LITERAL = re.compile(
    rb"""(?im)^\s*(?:self\.)?(?:api[_-]?key|password|passwd|access_token|client_secret)\s*[:=]\s*['\"]([^'\"\r\n]{6,})['\"]"""
)
KEY_PATTERNS = (
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(rb"\b(?:ghp_|gho_|github_pat_|sk_live_|sk-proj-)[A-Za-z0-9_-]{20,}\b"),
    re.compile(rb"\bAKIA[A-Z0-9]{16}\b"),
)
SAFE_PLACEHOLDERS = {
    b"OFFLINE-AUDIT-PLACEHOLDER",
    b"example-key",
    b"test-only",
    b"fake-test-key",
}


def git(*args: str) -> bytes:
    """Read Git objects only; never execute history contents."""
    # Fixed executable and argument arrays; no shell or untrusted executable.
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)  # nosec B603, B607


def risky_path(path: str) -> bool:
    """Flag legacy and raw dataset locations rather than infer redistribution rights."""
    name = path.rsplit("/", 1)[-1]
    return (
        path.startswith(("initial/", "results/", "data/private/", "data/raw/"))
        or name in {".DS_Store", ".env"}
        or (name.startswith(".env.") and name != ".env.example")
        or path.endswith(
            (
                ".pyc",
                ".pyo",
                ".sqlite",
                ".sqlite3",
                ".db",
                ".xls",
                ".xlsx",
                ".csv",
                ".zip",
                ".parquet",
                ".arrow",
                ".feather",
                ".pem",
                ".key",
            )
        )
    )


def secret_like(data: bytes) -> bool:
    return any(pattern.search(data) for pattern in KEY_PATTERNS) or any(
        match.group(1) not in SAFE_PLACEHOLDERS for match in LITERAL.finditer(data)
    )


def blobs(ref: str) -> Iterator[tuple[str, str]]:
    """Yield blob ID and path at a tree, including unusual filenames safely."""
    for entry in git("ls-tree", "-r", "-z", ref).split(b"\0"):
        if entry:
            metadata, path = entry.split(b"\t", 1)
            _, kind, digest = metadata.split()
            if kind == b"blob":
                yield digest.decode(), path.decode("utf-8", "replace")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--tree", metavar="REF", help="scan one current tracked tree")
    scope.add_argument(
        "--history",
        action="store_true",
        help="scan all locally reachable commits and refs",
    )
    args = parser.parse_args()
    if args.history and git("rev-parse", "--is-shallow-repository").strip() == b"true":
        parser.error("history audit requires a full clone of all relevant refs")
    refs = (
        git("rev-list", "--all").decode().splitlines() if args.history else [args.tree]
    )
    entries: dict[tuple[str, str], str] = {}
    contents: dict[str, bytes] = {}
    for ref in refs:
        for digest, path in blobs(ref):
            entries.setdefault((digest, path), ref)
            if digest not in contents:
                contents[digest] = git("cat-file", "blob", digest)
    # Find known literal values without printing them, then check binary objects
    # as well: removing source does not remove compiled constants or old copies.
    known = {
        match.group(1)
        for data in contents.values()
        for match in LITERAL.finditer(data)
        if match.group(1) not in SAFE_PLACEHOLDERS
    }

    def matches(data: bytes) -> bool:
        return secret_like(data) or any(value in data for value in known)

    cached = {digest: matches(data) for digest, data in contents.items()}
    flagged = []
    for (digest, path), ref in entries.items():
        if risky_path(path):
            flagged.append((ref[:12], path, "legacy/raw/sensitive path"))
        if cached[digest]:
            flagged.append((ref[:12], path, "credential-like literal or known value"))
    if args.history:
        # Commit and annotated-tag metadata are reachable history too.
        metadata = [(ref, "commit") for ref in refs]
        tags = (
            git("for-each-ref", "--format=%(objectname)", "refs/tags")
            .decode()
            .splitlines()
        )
        metadata.extend(
            (ref, "tag") for ref in tags if git("cat-file", "-t", ref).strip() == b"tag"
        )
        for ref, kind in metadata:
            if matches(git("cat-file", kind, ref)):
                flagged.append(
                    (ref[:12], f"<{kind} metadata>", "credential-like content")
                )
    for ref, path, reason in flagged:
        print(f"{ref} {path}: {reason}")
    print(
        f"Inspected {len(entries)} unique blob/path pairs across {len(refs)} trees; {len(flagged)} flags. Values suppressed."
    )
    if flagged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
