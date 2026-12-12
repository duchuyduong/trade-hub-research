"""Verify source archive scope and installed distributions against tracked bytes."""

import json
import sys
import tarfile
import zipfile
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path


def verify(root: Path) -> None:
    files = {
        x["path"]: (root / x["path"]).read_bytes()
        for x in json.loads((root / "release/allowlist.json").read_text())["files"]
    }
    modules = {k: v for k, v in files.items() if k.startswith("trade_hub/")}
    (wheel,) = (root / "dist").glob("*.whl")
    (archive,) = (root / "dist").glob("*.tar.gz")
    with tarfile.open(archive) as src:
        seen = set()
        for item in src:
            if item.isdir():
                continue
            name = item.name.split("/", 1)[1]
            if not item.isfile() or name in seen:
                raise ValueError("unexpected source entry")
            seen.add(name)
            if name in files:
                stream = src.extractfile(item)
                if not stream or stream.read() != files[name]:
                    raise ValueError(name)
        generated = {"PKG-INFO", "setup.cfg"} | {
            "trade_hub_research.egg-info/" + s
            for s in (
                "PKG-INFO",
                "SOURCES.txt",
                "requires.txt",
                "dependency_links.txt",
                "top_level.txt",
                "entry_points.txt",
            )
        }
        if seen != {p for p in files if not p.startswith("interop/")} | generated:
            raise ValueError("source archive differs from scope")
    dist = distribution("trade-hub-research")
    with zipfile.ZipFile(wheel) as built:
        prefix = f"trade_hub_research-{dist.version}.dist-info/"
        expected = set(modules) | {
            prefix + p
            for p in (
                "METADATA",
                "WHEEL",
                "RECORD",
                "entry_points.txt",
                "top_level.txt",
                "licenses/LICENSE",
                "licenses/THIRD_PARTY_NOTICES.md",
            )
        }
        if set(built.namelist()) != expected or len(built.namelist()) != len(expected):
            raise ValueError("wheel scope")
        for name, data in modules.items():
            path = Path(str(dist.locate_file(name))).resolve()
            module = import_module(name[:-3].replace("/", "."))
            if (
                not module.__file__
                or Path(module.__file__).resolve() != path
                or path.is_relative_to(root)
                or path.read_bytes() != data
                or built.read(name) != data
            ):
                raise ValueError(name)
        for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
            if built.read(prefix + "licenses/" + name) != files[name]:
                raise ValueError(name)
    print(
        f"Verified installed wheel {dist.version}, {len(modules)} modules and source archive"
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
