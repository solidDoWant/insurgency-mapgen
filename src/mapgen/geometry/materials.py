"""The engine's game material (``char_tex_*``) of a map's textures and prop models, read from the game files.

A face's material file names a surface property (``$surfaceprop``), a static prop's model names one too, and the
game's ``surfaceproperties`` files give each surface property a game material. Only the derived one-byte codes leave
this module. A code is the engine's own value for the material; anything that cannot be read is ``UNKNOWN``.
"""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path
from typing import Any, Final

from srctools.bsp import BSP
from srctools.filesys import FileSystem, FileSystemChain, RawFileSystem, VirtualFileSystem, VPKFileSystem
from srctools.mdl import Model
from srctools.tokenizer import TokenSyntaxError
from srctools.vmt import Material

UNKNOWN: Final = 0

# The engine's name table (``s_TextureType`` of ``server_srv.so``). The letters are the Source SDK's; Insurgency's own
# materials use small numbers. The sha256 of the library read is
# 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483.
_LETTERS: Final = {
    "antlion": "A", "bloodyflesh": "B", "concrete": "C", "dirt": "D", "eggshell": "E", "flesh": "F", "grate": "G",
    "alienflesh": "H", "clip": "I", "grass": "J", "snow": "K", "plastic": "L", "metal": "M", "sand": "N",
    "foliage": "O", "computer": "P", "asphalt": "Q", "brick": "R", "slosh": "S", "tile": "T", "cardboard": "U",
    "vent": "V", "wood": "W", "glass": "Y", "warpshield": "Z",
}  # fmt: skip
_NUMBERED: Final = (
    "clay", "plaster", "rock", "rubber", "sheetrock", "cloth", "carpet", "paper", "upholstery", "puddle", "mud",
    "sandbarrel", "gravel",
)  # fmt: skip
NAMES: Final[dict[int, str]] = {
    **{ord(letter): f"char_tex_{name}" for name, letter in _LETTERS.items()},
    **{number: f"char_tex_{name}" for number, name in enumerate(_NUMBERED, start=1)},
}

# Files packed into a map are untrusted: larger ones are not read.
_MAX_PACKED: Final = {"materials/": 1024 * 1024, "models/": 64 * 1024 * 1024}
_MANIFEST: Final = "scripts/surfaceproperties_manifest.txt"
_UNREADABLE: Final = (
    OSError,
    ValueError,
    KeyError,
    IndexError,
    RecursionError,
    NotImplementedError,
    struct.error,
    zipfile.BadZipFile,
    TokenSyntaxError,
)


class MaterialError(ValueError):
    """The game folder cannot give the surface properties."""


def material_name(code: int) -> str:
    """The ``char_tex_*`` name of a code, or ``unknown``."""
    return NAMES.get(code, "unknown")


def _game_material(value: str) -> int:
    """A ``gamematerial`` value as the engine reads it: one non-digit character is that letter, else a number."""
    text = value.strip()
    if len(text) == 1 and not text.isdigit():
        code = ord(text.upper())
    elif text.isdigit():
        code = int(text)
    else:
        return UNKNOWN
    return code if code in NAMES else UNKNOWN


def surface_materials(files: FileSystem[Any]) -> dict[str, int]:
    """Each surface property's code, from the files the manifest lists, read in its order. A property takes the
    code of its ``base``, else what it had before (a redefinition), else that of ``default``; its own
    ``gamematerial`` wins."""
    table: dict[str, int] = {}
    try:
        manifest = files.read_kv1(_MANIFEST)
        for entry in manifest.find_all("surfaceproperties_manifest", "file"):
            for block in files.read_kv1(entry.value):
                if not block.has_children():
                    continue
                base = block["base", ""].casefold()
                code = table.get(base, UNKNOWN) if base else table.get(block.name, table.get("default", UNKNOWN))
                value = block["gamematerial", ""]
                table[block.name] = _game_material(value) if value else code
    except _UNREADABLE as error:
        raise MaterialError(f"cannot read the surface properties ({error})") from error
    return table


class _LooseFiles(RawFileSystem):
    """A real folder read as the engine reads it: a name matches whatever its case, an exact match first."""

    def __init__(self, path: Path) -> None:
        super().__init__(str(path))
        self._listings: dict[Path, dict[str, str]] = {}

    def _get_file(self, name: str) -> Any:
        return super()._get_file(self._on_disk(name))

    def _on_disk(self, name: str) -> str:
        folder = Path(self.path)
        parts: list[str] = []
        for wanted in name.replace("\\", "/").split("/"):
            if folder not in self._listings:
                try:
                    entries = [entry.name for entry in folder.iterdir()]
                except OSError:
                    entries = []
                # Of two names that differ only in case, the first in sorted order wins.
                self._listings[folder] = {entry.casefold(): entry for entry in sorted(entries, reverse=True)}
            exact = (folder / wanted).exists()
            parts.append(wanted if exact else self._listings[folder].get(wanted.casefold(), wanted))
            folder /= parts[-1]
        return "/".join(parts)


def _packed_files(bsp: BSP) -> dict[str, str | bytes]:
    """The materials and models packed in the map, by lower-case path."""
    found: dict[str, str | bytes] = {}
    try:
        for info in bsp.pakfile.infolist():
            name = info.filename.replace("\\", "/").lower()
            limit = next((size for prefix, size in _MAX_PACKED.items() if name.startswith(prefix)), None)
            if limit is not None and name.endswith((".vmt", ".mdl")) and info.file_size <= limit:
                found[name] = bsp.pakfile.read(info)
    except _UNREADABLE:
        return {}
    return found


def _confined(name: str) -> str | None:
    """`name` as a lower-case relative path, or None when it would leave its folder."""
    path = Path(name.replace("\\", "/").lower())
    if path.is_absolute() or ".." in path.parts:
        return None
    return path.as_posix()


class MaterialReader:
    """The codes of one map's textures and prop models. Files packed in the map win over the game's; in the game
    folder a loose file wins over one in a VPK."""

    def __init__(self, bsp: BSP, game_dir: Path) -> None:
        """`game_dir` is the game install, or its ``insurgency`` content folder."""
        content = game_dir / "insurgency" if (game_dir / "insurgency").is_dir() else game_dir
        if not content.is_dir():
            raise MaterialError(f"{game_dir}: no such folder")
        try:
            game: list[FileSystem[Any]] = [_LooseFiles(content)]
            game += [VPKFileSystem(str(path)) for path in sorted(content.glob("*_dir.vpk"))]
        except _UNREADABLE as error:
            raise MaterialError(f"{game_dir}: cannot read the game files ({error})") from error
        self._surfaces = surface_materials(FileSystemChain(*game))
        self._files = FileSystemChain(VirtualFileSystem(_packed_files(bsp)), *game)
        self._textures: dict[str, int] = {}
        self._models: dict[str, int] = {}

    def texture_code(self, texture: str) -> int:
        """The code of the material a face names (without ``materials/`` or ``.vmt``)."""
        if texture not in self._textures:
            self._textures[texture] = self._read_texture(texture)
        return self._textures[texture]

    def _read_texture(self, texture: str) -> int:
        name = _confined(texture)
        if name is None:
            return UNKNOWN
        try:
            path = f"materials/{name}.vmt"
            with self._files[path].open_str() as stream:
                material = Material.parse(stream, path)
            surface = material.apply_patches(self._files).get("$surfaceprop", "")
        except _UNREADABLE:
            return UNKNOWN
        # The game gives a material that names no surface property the one called "default".
        return self._surfaces.get(surface.casefold() or "default", UNKNOWN)

    def model_code(self, model: str, models_root: Path | None) -> int:
        """The code of a model's surface property. `models_root` (the folder that holds ``models/``) wins over the
        map and the game."""
        if model not in self._models:
            self._models[model] = self._read_model(model, models_root)
        return self._models[model]

    def _read_model(self, model: str, models_root: Path | None) -> int:
        name = _confined(model)
        if name is None:
            return UNKNOWN
        name = Path(name).with_suffix(".mdl").as_posix()
        try:
            system: FileSystem[Any] = self._files
            path = name
            if models_root is not None and (models_root / name).is_file():
                system, path = RawFileSystem(str((models_root / name).parent)), Path(name).name
            surface = Model(system, system[path]).surfaceprop
        except _UNREADABLE:
            return UNKNOWN
        return self._surfaces.get(surface.casefold(), UNKNOWN)
