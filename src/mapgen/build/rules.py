"""The server rules a round was played under, recorded in ``summary.json`` and checked by calibration.

Every value says where it comes from: ``sent`` is what the build sent to the server (the game does not print
these settings back in its logs), ``observed`` would be a value read from the game's own output. A value the
build never sets is ``null`` with source ``unset``: the game's default applies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final, Literal

Source = Literal["sent", "observed", "unset"]

# The settings profile the round servers play (docs/design/phase-4.md): counterattacks off, fixed bot counts.
ROUND_SERVER: Final = "round-server"

# The rule names, in the order a mismatch is reported.
RULE_NAMES: Final = (
    "counterattack_disabled",
    "counterattack_seconds",
    "reinforcement_waves",
    "wave_seconds",
    "bots_per_team",
    "bots_scale_with_players",
    "round_seconds",
)


@dataclass
class Rule:
    value: bool | int | None
    source: Source


@dataclass
class ServerRules:
    """The profile name and the effective value of each rule that changes the defenders."""

    profile: str = ROUND_SERVER
    rules: dict[str, Rule] = field(default_factory=dict)


def sent_rules(
    *, bots_per_team: int, round_minutes: int, director: bool, wave_seconds: int, profile: str = ROUND_SERVER
) -> ServerRules:
    """The rules of a round server started with ``round_recipe``: counterattacks off, fixed bot counts, and
    reinforcement waves only when the director plugin runs."""
    values: dict[str, Rule] = {
        "counterattack_disabled": Rule(True, "sent"),
        "counterattack_seconds": Rule(None, "unset"),
        "reinforcement_waves": Rule(director, "sent"),
        "wave_seconds": Rule(wave_seconds if director else None, "sent" if director else "unset"),
        "bots_per_team": Rule(bots_per_team, "sent"),
        "bots_scale_with_players": Rule(False, "sent"),
        "round_seconds": Rule(round_minutes * 60, "sent"),
    }
    return ServerRules(profile, {name: values[name] for name in RULE_NAMES})


def rule_values(document: Any) -> tuple[str, dict[str, Any]] | None:
    """The profile and the value of each rule of a summary's ``rules`` block, or ``None`` when it has none."""
    if not isinstance(document, dict) or not isinstance(document.get("rules"), dict):
        return None
    block = document["rules"]
    entries = block.get("rules")
    if not isinstance(entries, dict):
        return None
    values = {k: v.get("value") for k, v in entries.items() if isinstance(v, dict)}
    return str(block.get("profile")), values


def rule_mismatches(recorded: tuple[str, dict[str, Any]], played: ServerRules) -> list[str]:
    """One line for each rule (and the profile) whose recorded value differs from the played one."""
    profile, values = recorded
    out = []
    if profile != played.profile:
        out.append(f"profile: baseline {profile!r}, simulator {played.profile!r}")
    for name in RULE_NAMES:
        if name not in values:
            out.append(f"{name}: not recorded")
        elif values[name] != played.rules[name].value:
            out.append(f"{name}: baseline {values[name]!r}, simulator {played.rules[name].value!r}")
    return out
