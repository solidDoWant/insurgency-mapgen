"""Which puppet of a measurement run measures: always the one in the lowest squad slot, so a run with a
teammate measures with the same kit as a run of one puppet, whichever puppet's command the engine runs
first."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"


def _function(name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    source = "".join(path.read_text() for path in sorted(SOURCEMOD.glob("*.inc")))
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def test_only_the_puppet_in_the_lowest_slot_begins_the_measurement() -> None:
    body = _function("MeasureRunCmd")
    begin = body.index("MeasureBegin(client);")
    guard = body.rfind("if (client != MeasurePuppet())", 0, begin)
    assert guard != -1, "MeasureBegin runs for any ready puppet"
    # The guard returns before the measurement begins, and it comes after the readiness check, so a puppet
    # that is not ready still gets its spawn or kit step.
    assert "return Plugin_Continue;" in body[guard:begin]
    assert body.index("MeasureWait(client, reason);") < guard


def test_the_measuring_puppet_is_the_one_holding_the_lowest_squad_and_slot() -> None:
    body = _function("MeasurePuppet")
    assert "g_puppets[i]" in body
    assert "HeldSlot(" in body
    # Squad first, then the slot within it.
    assert re.search(r"squad < bestSquad \|\| \(squad == bestSquad && slot < bestSlot\)", body)
    assert re.search(r"if \(squad < 0 \|\| slot < 0\)\s*\{\s*continue;", body)
