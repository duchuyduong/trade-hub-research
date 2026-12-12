"""Install one checksum-pinned Linux CI scanner outside the repository payload."""

from __future__ import annotations

import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz"
SHA256 = "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb"


def main() -> None:
    target = Path(sys.argv[1])
    # Fixed HTTPS publisher URL, no caller URL/credentials or generic extraction.
    with urllib.request.urlopen(URL, timeout=60) as response:  # nosec B310
        data = response.read(64 * 1024 * 1024 + 1)
    if len(data) > 64 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("scanner publisher checksum/size mismatch")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        member = archive.getmember("gitleaks")
        if not member.isfile() or member.size > 100 * 1024 * 1024:
            raise ValueError("unexpected scanner archive member")
        stream = archive.extractfile(member)
        if stream is None:
            raise ValueError("scanner member absent")
        binary = stream.read()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(binary)
    target.chmod(0o755)


if __name__ == "__main__":
    main()
