"""One path from a built map to a build request and its local build folder.

``mapgen remote-build`` and ``mapgen generate`` both call ``prepare_build``, so the
request the service gets and the files kept beside the downloaded BSP (the VMF, the
map script and the id map that validation reads) are the same for both.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mapgen.build.remote import pack_request
from mapgen.build.speccheck import require_written_map, written_map_warnings
from mapgen.build.vmf import BuiltMap


def request_options(
    *,
    rounds: int,
    round_minutes: int,
    timescale: int,
    tickrate: int | None = None,
    bots_per_team: int | None = None,
    insurgent_bots: int | None = None,
    objective_check: bool = False,
    director: Mapping[str, int] | None = None,
    puppets: int = 0,
    puppets_insurgent: int = 0,
    puppet_fire: bool = True,
    puppet_hold: bool = False,
    puppet_rack: bool = True,
    puppet_charges: bool = True,
    puppet_intents: bool = False,
    puppet_strategy: Mapping[str, float] | None = None,
    puppet_model: str | None = None,
    puppet_model_aim_spread: float = 0.0,
    puppet_model_exam_order: bool = False,
) -> dict[str, Any]:
    """The ``options.json`` members; optional ones are left out when unset."""
    options: dict[str, Any] = {"rounds": rounds, "round_minutes": round_minutes, "timescale": timescale}
    if tickrate is not None:
        options["tickrate"] = tickrate
    if bots_per_team is not None:
        options["bots_per_team"] = bots_per_team
    if insurgent_bots is not None:
        options["insurgent_bots"] = insurgent_bots
    if objective_check:
        options["objective_check"] = True
    if director is not None:
        options["director"] = True
        options.update(director)
    if puppets:
        options["puppets"] = puppets
    if puppets_insurgent:
        options["puppets_insurgent"] = puppets_insurgent
    if not puppet_fire:
        options["puppet_fire"] = False
    if puppet_hold:
        options["puppet_hold"] = True
    on_by_default = {"puppet_rack": puppet_rack, "puppet_charges": puppet_charges}
    options |= {name: False for name, value in on_by_default.items() if not value}
    if puppet_intents:
        options["puppet_intents"] = True
    if puppet_strategy is not None:
        options["puppet_strategy"] = dict(puppet_strategy)
    model = {
        "puppet_model": puppet_model,
        "puppet_model_aim_spread": puppet_model_aim_spread,
        "puppet_model_exam_order": puppet_model_exam_order,
    }
    options |= {name: value for name, value in model.items() if value}
    return options


def write_local_files(built: BuiltMap, folder: Path) -> None:
    """Write ``<map>.vmf``, ``<map>.txt``, ``<map>.ids.json`` and the overview files into ``folder``.

    The overview files keep their game-folder paths (``resource/overviews/``, ``materials/overviews/``)
    so the folder can be copied over the game folder that serves the map and its fastdl."""
    folder.mkdir(parents=True, exist_ok=True)
    for suffix, content in ((".vmf", built.vmf), (".txt", built.script), (".ids.json", built.ids)):
        (folder / f"{built.name}{suffix}").write_text(content, encoding="utf-8", newline="\n")
    for relative, data in built.overview:
        target = folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def spec_sha256(built: BuiltMap) -> str:
    """The hash of what a build compiles (the VMF and the map script), so the service can tell that two builds
    are of the same revision."""
    digest = hashlib.sha256()
    for text in (built.vmf, built.script):
        digest.update(len(text.encode("utf-8")).to_bytes(8, "big"))
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def prepare_build(built: BuiltMap, folder: Path, options: Mapping[str, int | str], vmf: bytes | None = None) -> bytes:
    """Write the local files into ``folder`` and return the build request tar.

    ``vmf`` replaces the generated VMF in the request only (``remote-build --vmf``).
    The VMF and script that would be compiled are read back and checked against the spec first;
    ``SpecMismatch`` ends the call before anything is sent.
    """
    sent = vmf if vmf is not None else built.vmf.encode("utf-8")
    if built.spec is not None:
        text = sent.decode("utf-8", errors="replace")
        require_written_map(built.spec, text, built.script, built.name)
        for warning in written_map_warnings(built.spec, text):
            print(f"mapgen: note: {warning}", file=sys.stderr)
    write_local_files(built, folder)
    return pack_request(built.name, sent, built.script.encode("utf-8"), dict(options))
