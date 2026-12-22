"""The perception settings of a level-1 run, between their config form, `Level1Config` and the fingerprint.

`position_noise` (with its `concealment` and `glare`), `low_light`, `health_noise`, `voice_lines` and `team_skills` are
the fields of `Level1Config` that decide how well a bot sees, hears and is told. The `level1:` mapping of a config and
the fingerprint of a checkpoint hold them in the same plain form, so one reader serves both: what a run was
trained with is what a pin restores.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from mapgen.sim.settings import Concealment, Darkness, Glare, HealthNoise, PositionNoise, SettingsError
from mapgen.sim.skillknobs import TeamSkills

if TYPE_CHECKING:
    from mapgen.sim.level1env import Level1Config

PERCEPTION_KEYS: Final = ("health_noise", "low_light", "position_noise", "team_skills", "voice_lines")
_NESTED: Final[dict[type[Any], dict[str, type[Any]]]] = {PositionNoise: {"concealment": Concealment, "glare": Glare}}


def _tuples(value: Any) -> Any:
    """`value` with every list as a tuple: the settings are hashed, and a config file has only lists."""
    return tuple(_tuples(v) for v in value) if isinstance(value, list | tuple) else value


def _lists(value: Any) -> Any:
    """`value` with every tuple as a list, as it reads back from a JSON file."""
    if isinstance(value, dict):
        return {k: _lists(v) for k, v in value.items()}
    return [_lists(v) for v in value] if isinstance(value, list | tuple) else value


def _settings(cls: type[Any], values: Any, name: str) -> Any:
    if not isinstance(values, Mapping):
        raise SettingsError(f"{name} must be a mapping ({{}} gives the defaults), not {values!r}")
    unknown = sorted(str(k) for k in set(values) - {f.name for f in dataclasses.fields(cls)})
    if unknown:
        raise SettingsError(f"unknown keys for {name}: {', '.join(unknown)}")
    for f in dataclasses.fields(cls):
        # The classes only loop over these fields, so without this check a mapping passes as a list of its keys.
        if isinstance(f.default, tuple) and not isinstance(values.get(f.name, ()), list | tuple):
            raise SettingsError(f"{name}.{f.name} must be a list, not {values[f.name]!r}")
    nested = _NESTED.get(cls, {})
    built = {
        k: _settings(nested[k], v, f"{name}.{k}") if k in nested and v is not None else _tuples(v)
        for k, v in values.items()
    }
    try:
        return cls(**built)
    except SettingsError as error:
        raise SettingsError(f"{name}: {error}") from error
    except TypeError as error:
        raise SettingsError(f"{name}: a value has the wrong type ({error})") from error


def read_perception(values: Mapping[str, Any]) -> dict[str, Any]:
    """The `Level1Config` fields that `values` names, from their plain form. A noise that is null stays off, and an
    empty mapping turns it on with its defaults. An unknown key or a bad value raises `SettingsError` with its name."""
    fields: dict[str, Any] = {}
    noise = values.get("position_noise")
    if isinstance(noise, Mapping) and "darkness" in noise:
        # The old place of `low_light`. Null there was the default and says nothing.
        values = {**values, "position_noise": {k: v for k, v in noise.items() if k != "darkness"}}
        if noise["darkness"] is not None:
            values.setdefault("low_light", noise["darkness"])
    for name, cls in (("health_noise", HealthNoise), ("low_light", Darkness), ("position_noise", PositionNoise)):
        if name in values:
            fields[name] = None if values[name] is None else _settings(cls, values[name], name)
    if "team_skills" in values:
        fields["team_skills"] = _settings(TeamSkills, values["team_skills"], "team_skills")
    if "voice_lines" in values:
        if not isinstance(values["voice_lines"], bool):
            raise SettingsError(f"voice_lines must be true or false, not {values['voice_lines']!r}")
        fields["voice_lines"] = values["voice_lines"]
    return fields


def perception_document(config: Level1Config) -> dict[str, Any]:
    """The perception settings of `config` in their plain form, every value included, as `read_perception` reads."""

    def plain(value: Any) -> Any:
        return value if value is None or isinstance(value, bool) else _lists(dataclasses.asdict(value))

    return {name: plain(getattr(config, name)) for name in PERCEPTION_KEYS}
