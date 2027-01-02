"""Fail when a published page is missing from the navigation.

Zensical's strict mode checks links but not navigation, so a page left out of
``nav`` in ``zensical.toml`` would be published with no way to reach it.

Run with ``python tools/docs/check_nav.py``; ``just build-docs`` does so first.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path
from typing import TypeAlias

DOCS_DIR = Path("docs")
CONFIG = Path("zensical.toml")
UNPUBLISHED: tuple[str, ...] = ()

Nav: TypeAlias = "str | list[Nav] | dict[str, Nav]"


def nav_pages(node: Nav) -> set[str]:
    """Collect every page path in a ``nav`` value, however deeply nested."""
    if isinstance(node, str):
        return {node}
    children = node.values() if isinstance(node, dict) else node
    return {page for child in children for page in nav_pages(child)}


def main() -> int:
    """Report published pages that ``nav`` does not list."""
    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    listed = nav_pages(config["project"]["nav"])
    pages = {p.relative_to(DOCS_DIR).as_posix() for p in DOCS_DIR.rglob("*.md")}
    missing = sorted(p for p in pages - listed if not p.startswith(UNPUBLISHED))
    for page in missing:
        print(f"error: docs/{page} is not in nav ({CONFIG})", file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
