"""Stock Insurgent bots in an engine-check run: the bot command, the fixture's nav mesh and its staleness guard."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
from pathlib import Path

import pytest
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment

from mapgen.build import engine_check as ec
from mapgen.build.gateway import UploadError, read_engine_check_upload
from mapgen.build.models import EngineCheckInput
from tests.build.test_engine_check_activity import BUILD, MAP, RUNS, WEAPONS, _seen, _setup
from tests.build.test_gateway import engine_check_files, make_tar

NAV = b"\xce\xfa\xed\xfe nav stand-in"


def _with_bots(monkeypatch: pytest.MonkeyPatch, bots: int) -> None:
    """Give the light run ``bots`` stock bots, and every other run none, in every plan."""
    real = ec.plan

    def plan(*args: object, **kwargs: object) -> list[list[ec.EngineRun]]:
        lanes = real(*args, **kwargs)  # ty: ignore[invalid-argument-type]
        return [[dataclasses.replace(r, bots=bots if r.name == ec.LIGHT_RUN else 0) for r in lane] for lane in lanes]

    monkeypatch.setattr(ec, "plan", plan)


def _nav(folder: Path, vmf: bytes) -> None:
    (folder / f"{MAP}.nav").write_bytes(NAV)
    (folder / f"{MAP}.vmf.sha256").write_text(f"{hashlib.sha256(vmf).hexdigest()}  {MAP}.vmf\n")


def _run(acts: object) -> object:
    request = EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=WEAPONS)
    return asyncio.run(ActivityEnvironment().run(acts.engine_check, request))  # ty: ignore[missing-attribute]


def test_a_run_with_bots_adds_them_after_the_log_and_timescale_commands() -> None:
    run = ec.EngineRun(name="light", puppets=1, convars=(), bots=3)
    assert run.start_commands() == [*ec.START_COMMANDS, "ins_bot_add_t2 3"]


def test_a_run_without_bots_adds_none() -> None:
    assert ec.EngineRun(name="aim", puppets=1, convars=()).start_commands() == list(ec.START_COMMANDS)


def test_a_run_takes_at_most_eight_bots() -> None:
    assert ec.EngineRun(name="light", puppets=1, convars=(), bots=ec.MAX_BOTS).bots == 8
    with pytest.raises(ec.EngineCheckError, match="0 to 8"):
        ec.EngineRun(name="light", puppets=1, convars=(), bots=ec.MAX_BOTS + 1)


def test_a_nav_made_from_this_vmf_fits_it() -> None:
    vmf = b"versioninfo {}\n"
    assert ec.nav_source_error(vmf, f"{hashlib.sha256(vmf).hexdigest()}  {MAP}.vmf\n".encode()) is None


def test_a_nav_made_from_another_vmf_is_refused_naming_both_hashes() -> None:
    old, new = b"versioninfo {}\n", b"versioninfo { }\n"
    recorded = hashlib.sha256(old).hexdigest()
    error = ec.nav_source_error(new, f"{recorded}  {MAP}.vmf\n".encode())
    assert error is not None
    assert recorded in error
    assert hashlib.sha256(new).hexdigest() in error


def test_only_a_run_with_bots_has_the_nav_beside_the_map_and_sends_the_bot_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The game fills the Insurgent team with its own bots in every run; with a nav mesh they hunt the puppet.
    _with_bots(monkeypatch, 1)
    acts, folder = _setup(tmp_path, RUNS)
    _nav(folder, (folder / f"{MAP}.vmf").read_bytes())
    _run(acts)
    navs: dict[str, object] = {seen["run"]: seen["nav"] for seen in _seen(tmp_path)}
    assert navs.pop(ec.LIGHT_RUN) == [f"{MAP}.nav"]
    assert navs
    assert not any(navs.values())
    assert not list(tmp_path.glob(f"server/**/{MAP}.nav"))
    sent = (tmp_path / "stdin.txt").read_text().splitlines()
    assert sent.index("light ins_bot_add_t2 1") > sent.index("light sv_logecho 1")
    assert not [line for line in sent if "ins_bot_add" in line and not line.startswith("light ")]


def test_a_check_without_bots_ships_no_nav(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _with_bots(monkeypatch, 0)
    acts, folder = _setup(tmp_path, RUNS)
    _nav(folder, (folder / f"{MAP}.vmf").read_bytes())
    _run(acts)
    assert not (tmp_path / "server" / "insurgency" / "maps" / f"{MAP}.nav").exists()
    assert "ins_bot_add" not in (tmp_path / "stdin.txt").read_text()


def test_a_run_with_bots_fails_the_check_when_the_vmf_changed_since_the_nav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_bots(monkeypatch, 1)
    acts, folder = _setup(tmp_path, RUNS)
    made_from = (folder / f"{MAP}.vmf").read_bytes()
    _nav(folder, made_from)
    changed = made_from + b"// a moved wall\n"
    (folder / f"{MAP}.vmf").write_bytes(changed)
    with pytest.raises(ApplicationError) as raised:
        _run(acts)
    assert raised.value.non_retryable
    assert hashlib.sha256(made_from).hexdigest() in str(raised.value)
    assert hashlib.sha256(changed).hexdigest() in str(raised.value)
    assert not (tmp_path / "stdin.txt").exists()


def test_a_run_with_bots_fails_the_check_when_the_upload_has_no_nav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_bots(monkeypatch, 1)
    acts, folder = _setup(tmp_path, RUNS)
    (folder / f"{MAP}.nav").unlink()
    (folder / f"{MAP}{ec.NAV_SOURCE_SUFFIX}").unlink()
    with pytest.raises(ApplicationError, match=f"no {MAP}.nav"):
        _run(acts)


def _recorded(vmf: bytes) -> bytes:
    return f"{hashlib.sha256(vmf).hexdigest()}  {MAP}.vmf\n".encode()


def test_an_engine_check_upload_may_carry_the_nav_and_the_hash_of_its_vmf() -> None:
    files = engine_check_files()
    recorded = _recorded(files[f"{MAP}.vmf"])
    _, members, _ = read_engine_check_upload(make_tar({**files, f"{MAP}.nav": NAV, f"{MAP}.vmf.sha256": recorded}))
    assert members[f"{MAP}.nav"] == NAV
    assert members[f"{MAP}.vmf.sha256"] == recorded


def test_an_engine_check_upload_takes_a_twenty_megabyte_nav() -> None:
    files = engine_check_files()
    nav = bytes(20 * 1024 * 1024)
    upload = make_tar({**files, f"{MAP}.nav": nav, f"{MAP}.vmf.sha256": _recorded(files[f"{MAP}.vmf"])})
    _, members, _ = read_engine_check_upload(upload)
    assert len(members[f"{MAP}.nav"]) == len(nav)


def test_an_engine_check_upload_whose_nav_comes_from_another_vmf_is_refused_naming_both_hashes() -> None:
    files = engine_check_files()
    old = b"versioninfo { }\n"
    with pytest.raises(UploadError) as raised:
        read_engine_check_upload(make_tar({**files, f"{MAP}.nav": NAV, f"{MAP}.vmf.sha256": _recorded(old)}))
    assert hashlib.sha256(old).hexdigest() in str(raised.value)
    assert hashlib.sha256(files[f"{MAP}.vmf"]).hexdigest() in str(raised.value)


@pytest.mark.parametrize("name", [f"{MAP}.nav", f"{MAP}.vmf.sha256"])
def test_an_engine_check_upload_with_only_half_of_the_nav_pair_is_refused(name: str) -> None:
    with pytest.raises(UploadError, match="go together"):
        read_engine_check_upload(make_tar({**engine_check_files(), name: b"x"}))
