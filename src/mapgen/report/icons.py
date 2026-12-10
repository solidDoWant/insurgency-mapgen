"""The dashboard icon: the `<head>` links and the files that go next to every page."""

from pathlib import Path
from typing import Final

ICON_LINKS: Final = (
    '<link rel="icon" href="favicon.svg" type="image/svg+xml">'
    '<link rel="icon" href="favicon.png" type="image/png" sizes="32x32">'
    '<link rel="apple-touch-icon" href="apple-touch-icon.png">'
)
ICONS: Final = ("favicon.svg", "favicon.png", "apple-touch-icon.png")
_FOLDER: Final = Path(__file__).parent / "templates" / "site"


def icon_bytes(name: str) -> bytes:
    return (_FOLDER / name).read_bytes()


def write_icons(out: Path) -> list[Path]:
    """Copy the icon files into `out`; return their paths."""
    for icon in ICONS:
        (out / icon).write_bytes(icon_bytes(icon))
    return [out / icon for icon in ICONS]
