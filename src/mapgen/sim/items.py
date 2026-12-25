"""The item file: every table of weapons and gear that comes from the server's theater, made by one command.

``python -m mapgen.sim.items <theater> [--game <game directory>]`` writes the tables of `PARTS` from the theater
and the measurements (`mapgen.sim.guns.MEASUREMENTS_FILE`), and then `ITEMS_FILE`: the theater's hash, the hash of the
measurements and the hash of each part. With ``--game`` it reads the reload, rack, draw and holster times of every gun
from the game's model files, by the ``view_model`` that the theater names; without it those times stay as they are.
``--check`` writes nothing and says whether the item file is older than the theater or the measurements.

`verify` refuses parts that are not the ones the item file was made with, so tables of two theaters are never read
together. The parts stay their own files, and each has its own module that says what it holds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Final

SCHEMA_VERSION: Final = 1
_HERE: Final = Path(__file__).parent
ITEMS_FILE: Final = _HERE / "items.json"
MEASUREMENTS: Final = "item_measurements.json"
# The tables made from the theater (and, for the timings, from the game's models).
PARTS: Final = (
    "weapon_stats.json",
    "weapon_slots.json",
    "theater_reads.json",
    # What the thrown and launched items do; `theater_reads` writes it in the same step.
    "theater_items.json",
    # How a person's gun points beside the view, from the same step.
    "theater_handling.json",
    "live_classes.json",
    "weapon_timings.json",
    "kit_values.json",
    # The launchers, with what was measured of them (`mapgen.sim.launchers`).
    "launcher_table.json",
)


class ItemsError(ValueError):
    """Parts that do not belong to one item file, or an item file that cannot be made."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(path: Path = ITEMS_FILE) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ItemsError(f"{path.name} has schema {doc.get('schema_version')!r}, not {SCHEMA_VERSION}")
    return doc


def changed(directory: Path = _HERE) -> list[str]:
    """The files of `directory` (the parts and the measurements) that differ from the ones of its item file."""
    doc = manifest(directory / ITEMS_FILE.name)
    wanted = {**doc["parts"], MEASUREMENTS: doc["measurements_sha256"]}
    return [name for name, digest in sorted(wanted.items()) if _sha256(directory / name) != digest]


def verify(directory: Path = _HERE) -> None:
    """Raise `ItemsError` when a part or the measurements changed after the item file was made."""
    if names := changed(directory):
        raise ItemsError(
            f"{', '.join(names)} changed after {ITEMS_FILE.name} was made, so the item tables may be of different "
            "theaters; run `python -m mapgen.sim.items <theater>`"
        )


def document(theater_file: str, merged_sha256: str, directory: Path = _HERE) -> dict[str, Any]:
    """The item file of the parts in `directory`, made from the theater `theater_file`."""
    return {
        "schema_version": SCHEMA_VERSION,
        "theater": {"file": theater_file, "merged_sha256": merged_sha256},
        "measurements_sha256": _sha256(directory / MEASUREMENTS),
        "parts": {name: _sha256(directory / name) for name in PARTS},
    }


def check(theater: Path, directory: Path = _HERE) -> list[str]:
    """Why the item file is older than `theater` or its own inputs; empty when it is not."""
    from mapgen.build import theater as theater_files  # noqa: PLC0415 (the simulator reads this module at import)

    doc = manifest(directory / ITEMS_FILE.name)
    found = []
    if theater_files.load_path(theater).merged_sha256() != doc["theater"]["merged_sha256"]:
        found.append(f"the theater differs from the one of the item file ({doc['theater']['file']})")
    found += [f"{name} differs from the one of the item file" for name in changed(directory)]
    return found


def view_models(theater: Any) -> dict[str, str]:
    """The view model of each weapon of a loaded theater that names one."""
    from mapgen.build import theater as theater_files  # noqa: PLC0415

    block = theater.root.child("weapons")
    weapons = [] if block is None else theater_files.resolve_imports(block)
    named = {d.name.lower(): d.leaf("view_model") for d in weapons}
    return {weapon: model for weapon, model in sorted(named.items()) if model}


def make(theater: Path, game: Path | None) -> None:
    """Write every part from `theater`, and the item file."""
    import tempfile  # noqa: PLC0415

    from mapgen.analyze.output import dumps  # noqa: PLC0415
    from mapgen.build import theater as theater_files  # noqa: PLC0415

    loaded = theater_files.load_path(theater)
    # Each part is made in its own process: a module reads the parts at import, and the later ones need the new ones.
    stats = ["-m", "mapgen.sim.weapon_stats", str(theater)]
    steps = [stats]
    if game is not None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as views:
            json.dump(view_models(loaded), views)
        # The stat table gives the rates of the sequences, and then holds the times that they give.
        steps += [["-m", "mapgen.sim.weapon_timings", str(game), views.name], stats]
    steps += [
        ["-m", "mapgen.sim.theater_reads", str(theater)],
        ["-m", "mapgen.sim.live_classes", str(theater)],
        ["-m", "mapgen.sim.launchers", str(theater)],
        # The rows of the stock class kits that come from the stat table.
        ["-m", "mapgen.sim.weapon_stats", "--kit-values"],
        # A gun with no time of its own stops here, so the item file is not written.
        ["-c", "from mapgen.sim import weapon_stats as w; w.check_timings(w.load())"],
    ]
    for step in steps:
        _run(step)
    ITEMS_FILE.write_bytes(dumps(document(theater.name, loaded.merged_sha256())))


def _run(args: list[str]) -> None:
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415 (our own modules)

    # MAKING: the parts do not match the item file while they are being written.
    done = subprocess.run([sys.executable, *args], env={**os.environ, MAKING: "1"}, check=False)
    if done.returncode != 0:
        raise ItemsError(f"`python {' '.join(args)}` failed; {ITEMS_FILE.name} was not written")


# Set in the processes of `make`, which read the parts while they are being written.
MAKING: Final = "MAPGEN_MAKING_ITEMS"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mapgen.sim.items", description="Make or check the item file.")
    parser.add_argument("theater", type=Path)
    parser.add_argument("--game", type=Path, help="the game directory with the model files")
    parser.add_argument("--check", action="store_true", help="write nothing; say whether the item file is out of date")
    args = parser.parse_args(argv)
    try:
        if args.check:
            found = check(args.theater)
            print("\n".join(found) if found else "the item file is up to date")
            return 1 if found else 0
        make(args.theater, args.game)
    except ItemsError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
