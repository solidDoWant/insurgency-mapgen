"""A simulator model's source cannot change without its version number changing."""

import ast
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from mapgen.sim import fingerprint, model_versions
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level2env import Level2Config

PINS = Path(__file__).with_name("model_source_hashes.json")
SIM = Path(model_versions.__file__).parent
VERSIONS = {
    "movement": model_versions.MOVEMENT_VERSION,
    "gun": model_versions.GUN_VERSION,
    "recoil": model_versions.RECOIL_VERSION,
    "hit_model": model_versions.HIT_MODEL_VERSION,
    "ladders": model_versions.LADDERS_VERSION,
    "turn_aim_limits": model_versions.TURN_AIM_LIMITS_VERSION,
    "weapon_lowering": model_versions.WEAPON_LOWERING_VERSION,
    "pickup": model_versions.PICKUP_VERSION,
}


def source_hash(model: str) -> str:
    digest = hashlib.sha256()
    for name in model_versions.MODEL_SOURCES[model]:
        digest.update(name.encode() + b"\0" + (SIM / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def test_every_versioned_model_has_sources() -> None:
    assert set(model_versions.MODEL_SOURCES) == set(VERSIONS)


@pytest.mark.parametrize("model", sorted(VERSIONS))
def test_model_source_change_comes_with_a_version_bump(model: str) -> None:
    """`model_source_hashes.json` keeps, for each model, the hash of its source at each version. Add an entry for a
    new version; never edit an old one."""
    history = {int(v): h for v, h in json.loads(PINS.read_text(encoding="utf-8"))[model].items()}
    version, current = VERSIONS[model], source_hash(model)
    hint = f"bump the {model} version in mapgen/sim/model_versions.py and add `{version + 1}: {current}` to {PINS.name}"
    assert max(history) == version, f"the pinned history ends at version {max(history)}, the code says {version}"
    assert history[version] == current, f"the {model} source changed without a version bump: {hint}"
    assert [v for v, h in history.items() if h == current] == [version], f"an earlier version has this hash: {hint}"


def test_no_pinned_hash_of_master_changes() -> None:
    """An entry that is on master stays as it is: a checkpoint may name its version."""
    root = PINS.parents[2]
    base = subprocess.run(["git", "merge-base", "origin/master", "HEAD"], cwd=root, capture_output=True, check=False)
    if base.returncode:
        pytest.skip("this checkout has no origin/master to compare with")
    path = f"{base.stdout.decode().strip()}:{PINS.relative_to(root)}"
    old = json.loads(subprocess.run(["git", "show", path], cwd=root, capture_output=True, check=True).stdout)
    assert changed_pins(old, json.loads(PINS.read_text(encoding="utf-8"))) == []


def changed_pins(old: dict[str, dict[str, str]], new: dict[str, dict[str, str]]) -> list[str]:
    return [f"{m} {v}" for m, pins in old.items() for v, h in pins.items() if new.get(m, {}).get(v) != h]


def test_an_edited_or_deleted_pin_is_found_and_a_new_one_is_not() -> None:
    old = {"gun": {"1": "a", "2": "b"}}
    assert changed_pins(old, {"gun": {"1": "a", "2": "b", "3": "c"}}) == []
    assert changed_pins(old, {"gun": {"1": "a", "2": "x"}}) == ["gun 2"]
    assert changed_pins(old, {"gun": {"2": "b"}}) == ["gun 1"]


def _imported(module: str) -> set[str]:
    """The simulator modules that `module` imports, at the top or inside a function."""
    out: set[str] = set()
    for node in ast.walk(ast.parse((SIM / f"{module}.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module == "mapgen.sim":
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("mapgen.sim."):
            out.add(str(node.module).split(".")[2])
    return {name for name in out if (SIM / f"{name}.py").exists()}


def test_every_module_a_level1_or_level2_round_plays_belongs_to_a_model() -> None:
    found: set[str] = set()
    todo = {"level1env", "level1loop", "level2env"}
    while todo:
        found |= todo
        todo = {name for module in todo for name in _imported(module)} - found
    rules = {name for names in model_versions.RULE_SOURCES.values() for name in names if "." not in name}
    owned = {name.removesuffix(".py") for names in model_versions.MODEL_SOURCES.values() for name in names} | rules
    assert found - owned - set(model_versions.NO_RULE) == set(), "add each to RULE_SOURCES, or to NO_RULE with a reason"
    assert (rules | set(model_versions.NO_RULE)) - found == set(), "no round imports these any more"
    assert owned & set(model_versions.NO_RULE) == set()


@pytest.mark.parametrize("group", sorted(model_versions.RULE_SOURCES))
def test_a_changed_line_in_a_rule_file_changes_the_digest_and_a_comment_does_not(group: str, tmp_path: Path) -> None:
    files = model_versions.rule_files(group)
    assert len({f.name for f in files}) == len(files)
    for file in files:
        copy, source = tmp_path / file.name, file.read_text(encoding="utf-8")
        copy.write_text(source)
        before = model_versions.code_digest([copy])
        copy.write_text(source + "\nadded = 1\n")
        assert model_versions.code_digest([copy]) != before, file.name
        if file.suffix == ".py":
            copy.write_text(source + "\n# A comment.\n")
            assert model_versions.code_digest([copy]) == before, file.name


@pytest.mark.parametrize("group", sorted(model_versions.RULE_SOURCES))
def test_a_changed_rule_asks_for_the_exams_of_level_1_and_level_2_again(
    group: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def prints() -> list[fingerprint.Fingerprint]:
        return [fingerprint.level1_fingerprint(Level1Config()), fingerprint.level2_fingerprint(Level2Config())]

    before, real = prints(), model_versions.rule_digest
    monkeypatch.setattr(model_versions, "rule_digest", lambda g: "changed" if g == group else real(g))
    for old, new in zip(before, prints(), strict=True):
        assert fingerprint.compare(old, new) == fingerprint.Verdict("reexamine", (f"{group}_rules",))
        assert {"movement", "ladders", "recoil", "gun", "turn_aim_limits"} <= set(new["models"])
