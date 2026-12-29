"""The version of the dashboard's scripts, style sheet and page code: one hash that changes when any of them does.

The pages ask for their assets as `name?v=VERSION`, and the live server reports the version, so a page that
is open with older files can say so.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Final

_HERE: Final = Path(__file__).parent
_TEMPLATES: Final = _HERE / "templates" / "site"
FILES: tuple[Path, ...] = (
    *(_TEMPLATES / name for name in ("site.css", "site.js", "ui.js", "live.js", "player.js", "map3d.js")),
    *(_HERE / name for name in ("copy.py", "map3d.py", "player.py", "site.py", "core_site.py", "runs.py")),
)
# The asset tags that get the version. Run-folder text is escaped in the pages, so it cannot match.
_TAGS: Final = (
    *(f'<script src="{name}' for name in ("site.js", "ui.js", "live.js", "player.js", "map3d.js")),
    '<link rel="stylesheet" href="site.css',
)
# Sets the theme that the reader chose before the page is drawn.
THEME_SCRIPT: Final = (
    '<script>try{var t=localStorage.getItem("theme");if(t)document.documentElement.setAttribute("data-theme",t)}'
    "catch(e){}</script>"
)
_seen: dict[tuple[tuple[str, int, int], ...], str] = {}


def version() -> str:
    """A short hash of the files in `FILES`; they are read again only when a size or time changed."""
    stats = [(path, path.stat()) for path in FILES]
    signature = tuple((str(path), stat.st_size, stat.st_mtime_ns) for path, stat in stats)
    found = _seen.get(signature)
    if found is None:
        digest = hashlib.sha256()
        for path, _stat in stats:
            digest.update(f"{path.name}\0".encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        found = digest.hexdigest()[:12]
        _seen.clear()
        _seen[signature] = found
    return found


def stamp(page: str) -> str:
    """`page` with the version on every asset address."""
    suffix = f'?v={version()}"'
    for tag in _TAGS:
        page = page.replace(f'{tag}"', tag + suffix)
    return page
