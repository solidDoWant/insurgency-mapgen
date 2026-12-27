"""The round server's SourceMod install: pinned versions, checksums, and the plugin."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from srctools.keyvalues import Keyvalues

from mapgen.build import playtest as pt
from mapgen.build.leader_spots import LEADER_SPOTS_FILE
from mapgen.build.measure import HALF_WIDTH, LEDGE_AHEAD, LEDGE_SLACK
from mapgen.build.puppet_level0 import INSURGENT_TEAM, SECURITY_TEAM
from tests.build.puppet_source import puppet_source

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
DOCKERFILE = ROOT / "images" / "builder" / "Dockerfile"
SUM_LINE = re.compile(r"(?P<sha>[0-9a-f]{64})  (?P<name>\S+)")


def dockerfile_args() -> dict[str, str]:
    text = DOCKERFILE.read_text()
    return dict(re.findall(r"^ARG (MMSOURCE_BUILD|SOURCEMOD_BUILD)=(\S+)$", text, re.MULTILINE))


def pinned_sums() -> dict[str, str]:
    lines = (SOURCEMOD / "SHA256SUMS").read_text().splitlines()
    return {m["name"]: m["sha"] for m in map(SUM_LINE.fullmatch, lines) if m}


def test_every_download_in_the_dockerfile_has_a_sha256_sum() -> None:
    args = dockerfile_args()
    assert set(args) == {"MMSOURCE_BUILD", "SOURCEMOD_BUILD"}
    expected = {f"mmsource-{args['MMSOURCE_BUILD']}-linux.tar.gz", f"sourcemod-{args['SOURCEMOD_BUILD']}-linux.tar.gz"}
    assert set(pinned_sums()) == expected
    assert len(pinned_sums()) == len((SOURCEMOD / "SHA256SUMS").read_text().splitlines())


def test_dockerfile_checks_the_sums_before_it_unpacks_and_installs_the_plugin() -> None:
    text = DOCKERFILE.read_text()
    assert text.index("sha256sum --check --strict SHA256SUMS") < text.index("tar -xzf")
    assert "mapgen_telemetry.sp" in text
    assert "COPY --from=sourcemod /opt/sourcemod /opt/sourcemod" in text


def test_the_plugin_logs_every_documented_line() -> None:
    source = (SOURCEMOD / "mapgen_telemetry.sp").read_text()
    for line in (
        "mapgen_telemetry stage_start i=%d",
        "mapgen_telemetry stage_end i=%d reason=%s",
        "mapgen_telemetry %s i=%d team=%d t=%.2f",
        "mapgen_telemetry pos uid=%d team=%d x=%.1f y=%.1f z=%.1f pitch=%.1f yaw=%.1f t=%.2f",
        "mapgen_telemetry %s uid=%d team=%d t=%.2f",
        'PlayerEventLine("weapon_fire", event)',
        'PlayerEventLine("death", event)',
        "mapgen_telemetry teleported uid=%d team=%d x=%.1f y=%.1f z=%.1f",
        "mapgen_telemetry teleport_failed reason=bad_arguments",
        "mapgen_telemetry objective_state active=%d num=%d",
        "mapgen_telemetry cleared uid=%d team=%d x=%.1f y=%.1f z=%.1f",
        "security_inside=%d insurgents_inside=%d",
    ):
        assert line in source
    assert "#define SAMPLE_SECONDS 5.0" in source
    readme = (SOURCEMOD / "README.md").read_text()
    for event in (
        "stage_start",
        "stage_end",
        "captured",
        "destroyed",
        "pos",
        "teleported",
        "teleport_failed",
        "objective_state",
        "cleared",
        "weapon_fire",
        "death",
    ):
        assert f"`{event} " in readme


@pytest.mark.parametrize("plugin", ["mapgen_telemetry", "mapgen_director", "mapgen_puppet"])
def test_the_plugin_compiles_with_spcomp(tmp_path: Path, plugin: str) -> None:
    spcomp = shutil.which("spcomp64") or shutil.which("spcomp")
    if spcomp is None:
        pytest.skip("spcomp is not on PATH; the image build compiles the plugin")
    output = tmp_path / f"{plugin}.smx"
    result = subprocess.run(
        [spcomp, "-o", str(output), str(SOURCEMOD / f"{plugin}.sp")], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.stat().st_size > 0


def test_the_image_builds_the_director_disabled_with_its_gamedata() -> None:
    text = DOCKERFILE.read_text()
    assert "plugins/disabled/mapgen_director.smx /build/mapgen_director.sp" in text
    assert "cp /build/mapgen_director.games.txt /opt/sourcemod/addons/sourcemod/gamedata/" in text
    # The image builds from the repository root, whose .dockerignore sends only listed files.
    allowed = (ROOT / ".dockerignore").read_text().splitlines()
    for name in (
        "SHA256SUMS",
        "mapgen_telemetry.sp",
        "mapgen_director.sp",
        "mapgen_director.games.txt",
        "mapgen_cache.inc",
    ):
        assert f"!images/builder/sourcemod/{name}" in allowed


def test_the_director_logs_every_documented_line() -> None:
    source = (SOURCEMOD / "mapgen_director.sp").read_text()
    for line in (
        "mapgen_director lever=escort_leader",
        "mapgen_director unsupported reason=%s",
        "mapgen_director constructed action=%s team=%d i=%d uid=%d t=%.2f",
        "mapgen_director leader uid=%d x=%.1f y=%.1f z=%.1f stage=%d point=%d source=%s alive=%d team=%d fake=%d"
        " bot=%d flags=%d t=%.2f",
        "mapgen_director escort target=%s bot=%d t=%.2f",
        "mapgen_director escort_end bot=%d team=%d target=%s next=%s built=%.2f t=%.2f",
        "mapgen_director escort_rearm bot=%d after=%.2f t=%.2f",
        "mapgen_director wave n=%d respawned=%d stage=%d t=%.2f",
        "mapgen_director cache_charge stage=%d bot=%d t=%.2f",
        "mapgen_director cache_planted stage=%d bot=%d fuse=%.1f radius=%.1f t=%.2f",
        "mapgen_director leader_area stage=%d area=%d length=%.1f t=%.2f",
        "mapgen_director leader_fallback stage=%d reason=%s t=%.2f",
        "mapgen_director leader_cache stage=%d dist=%.1f sees=%d t=%.2f",
        "mapgen_director closest_to_cache stage=%d dist=%.1f sees=%d t=%.2f",
        "mapgen_director bot_timeline bot=%d action=%s dist=%.1f has_target=%d t=%.2f",
    ):
        assert line in source
    logged = set(re.findall(r'LogToGame\("mapgen_director (\w+)', source))
    readme = (SOURCEMOD / "README.md").read_text()
    assert logged == {
        "lever",
        "unsupported",
        "constructed",
        "leader",
        "leader_area",
        "leader_fallback",
        "escort",
        "escort_end",
        "escort_rearm",
        "wave",
        "cache_charge",
        "cache_planted",
        "leader_cache",
        "closest_to_cache",
        "bot_timeline",
    }
    for event in logged:
        assert re.search(rf"`mapgen_director {event}[ =]", readme), event


def puppet_detours() -> set[str]:
    """The functions of the director's gamedata file that mapgen_puppet detours: both plugins read that file."""
    sources = [p.read_text() for p in SOURCEMOD.glob("*.inc")] + [(SOURCEMOD / "mapgen_puppet.sp").read_text()]
    return {name for text in sources for name in re.findall(r'DynamicDetour\.FromConf\(conf, "([^"]+)"', text)}


def test_every_director_detour_is_in_its_gamedata_with_a_symbol_and_no_float_return() -> None:
    games = Keyvalues.parse((SOURCEMOD / "mapgen_director.games.txt").read_text())
    insurgency = games.find_key("Games").find_key("insurgency")
    signatures = {kv.real_name: kv["linux"] for kv in insurgency.find_key("Signatures")}
    functions = {kv.real_name: kv for kv in insurgency.find_key("Functions")}
    source = (SOURCEMOD / "mapgen_director.sp").read_text()
    detoured = set(re.findall(r'Detour(?:Post)?\(conf, "([^"]+)"', source))
    assert detoured
    assert detoured | puppet_detours() == set(functions)
    for function in functions.values():
        assert signatures[function["signature"]].startswith("@_Z")
        assert function["return"] in {"int", "void", "bool"}


def director_callbacks() -> tuple[dict[str, Keyvalues], dict[str, list[str]]]:
    """The director's gamedata functions, and each one's callback parameter types."""
    games = Keyvalues.parse((SOURCEMOD / "mapgen_director.games.txt").read_text())
    every = {kv.real_name: kv for kv in games.find_key("Games").find_key("insurgency").find_key("Functions")}
    functions = {name: function for name, function in every.items() if name not in puppet_detours()}
    source = (SOURCEMOD / "mapgen_director.sp").read_text()
    callbacks = dict(re.findall(r'Detour(?:Post)?\(conf, "([^"]+)", (\w+)\)', source))
    assert set(callbacks) == set(functions)
    parameters = {}
    for name, callback in callbacks.items():
        signature = re.search(rf"MRESReturn {callback}\(([^)]*)\)", source)
        assert signature is not None, name
        parameters[name] = [part.split()[0] for part in signature.group(1).split(",") if part.strip()]
    return functions, parameters


def test_a_detour_with_a_return_value_takes_the_return_handle_after_this() -> None:
    functions, parameters = director_callbacks()
    for name, function in functions.items():
        types = parameters[name]
        if types and types[0] == "Address":
            types = types[1:]
        takes_return = bool(types) and types[0] == "DHookReturn"
        assert takes_return == (function["return"] != "void"), name


def test_a_detour_given_this_takes_it_as_an_address_first() -> None:
    functions, parameters = director_callbacks()
    given = {name for name, function in functions.items() if function["this"] == "address"}
    assert given == {name for name, types in parameters.items() if types[:1] == ["Address"]}
    assert "CINSBotEscort::OnEnd" in given
    assert "CINSBotEscort::ctor" in given


def test_the_hot_director_detours_read_no_game_memory_and_log_nothing() -> None:
    source = (SOURCEMOD / "mapgen_director.sp").read_text()
    for callback in ("Detour_MarkBot", "Detour_IsIgnored"):
        body = re.search(rf"MRESReturn {callback}\(.*?\n}}", source, re.S)
        assert body is not None, callback
        for call in ("LoadFromAddress", "LogToGame", "GetEntityAddress", "ClientAt("):
            assert call not in body.group(0), (callback, call)


def test_the_director_logs_the_lever_at_every_round_start() -> None:
    source = (SOURCEMOD / "mapgen_director.sp").read_text()
    for function in ("OnPluginStart", "OnMapStart"):
        body = re.search(rf"void {function}\(\)(.*?)\n}}", source, re.S)
        assert body is not None
        assert "lever=escort_leader" not in body.group(1)
    round_start = re.search(r"void Event_RoundStart\([^)]*\)(.*?)\n}", source, re.S)
    assert round_start is not None
    assert "lever=escort_leader" in round_start.group(1)


def test_the_telemetry_plugin_samples_no_position_of_the_director_leader() -> None:
    name = re.compile(r'#define LEADER_NAME "([^"]+)"')
    telemetry = (SOURCEMOD / "mapgen_telemetry.sp").read_text()
    director = (SOURCEMOD / "mapgen_director.sp").read_text()
    leader = name.search(director)
    assert leader is not None
    assert leader.group(1) == pt.LEADER_NAME
    sampled = name.search(telemetry)
    assert sampled is not None
    assert sampled.group(1) == pt.LEADER_NAME
    sample = re.search(r"Action Timer_Sample\(Handle timer\)(.*?)\n}", telemetry, re.S)
    assert sample is not None
    body = sample.group(1)
    assert body.index("IsLeader(client)") < body.index("mapgen_telemetry pos")
    assert "CreateFakeClient(LEADER_NAME)" in director


def test_install_copies_the_addons_into_the_clone(tmp_path: Path) -> None:
    source = tmp_path / "image"
    plugin = source / "addons" / "sourcemod" / "plugins" / "mapgen_telemetry.smx"
    plugin.parent.mkdir(parents=True)
    plugin.write_bytes(b"x")
    (source / "addons" / "metamod.vdf").write_text("m")
    root = tmp_path / "server"
    assert pt.install_sourcemod(root, source)
    assert (root / "insurgency" / "addons" / "sourcemod" / "plugins" / "mapgen_telemetry.smx").read_bytes() == b"x"
    assert (root / "insurgency" / "addons" / "metamod.vdf").read_text() == "m"


def test_install_without_addons_in_the_image_does_nothing(tmp_path: Path) -> None:
    assert not pt.install_sourcemod(tmp_path / "server", tmp_path / "none")
    assert not (tmp_path / "server").exists()


def test_install_keeps_only_the_one_metamod_loader(tmp_path: Path) -> None:
    source = tmp_path / "image"
    (source / "addons" / "metamod").mkdir(parents=True)
    for name in ("metamod.vdf", "metamod_x64.vdf"):
        (source / "addons" / name).write_text("m")
    (source / "addons" / "metamod" / "other.vdf").write_text("n")
    root = tmp_path / "server"
    assert pt.install_sourcemod(root, source)
    addons = root / "insurgency" / "addons"
    assert sorted(p.name for p in addons.glob("*.vdf")) == ["metamod.vdf"]
    assert (addons / "metamod" / "other.vdf").exists()


def test_install_creates_the_sourcemod_config_where_sourcemod_looks(tmp_path: Path) -> None:
    source = tmp_path / "image"
    (source / "addons").mkdir(parents=True)
    root = tmp_path / "server"
    assert pt.install_sourcemod(root, source)
    assert (root / "insurgency" / "cfg" / "sourcemod" / "sourcemod.cfg").is_file()


def image_with_director(tmp_path: Path) -> Path:
    source = tmp_path / "image"
    plugins = source / "addons" / "sourcemod" / "plugins"
    (plugins / "disabled").mkdir(parents=True)
    (plugins / "mapgen_telemetry.smx").write_bytes(b"t")
    (plugins / "disabled" / "mapgen_director.smx").write_bytes(b"d")
    return source


def test_install_loads_the_director_only_when_asked(tmp_path: Path) -> None:
    source = image_with_director(tmp_path)
    root = tmp_path / "server"
    plugins = root / "insurgency" / "addons" / "sourcemod" / "plugins"
    assert pt.install_sourcemod(root, source)
    assert not (plugins / "mapgen_director.smx").exists()
    assert (plugins / "mapgen_telemetry.smx").read_bytes() == b"t"
    assert pt.install_sourcemod(root, source, director=True)
    assert (plugins / "mapgen_director.smx").read_bytes() == b"d"
    assert (plugins / "mapgen_telemetry.smx").read_bytes() == b"t"


def test_a_later_round_without_the_director_unloads_it_from_the_clone(tmp_path: Path) -> None:
    source = image_with_director(tmp_path)
    root = tmp_path / "server"
    assert pt.install_sourcemod(root, source, director=True)
    assert pt.install_sourcemod(root, source, director=False)
    assert not (root / "insurgency" / "addons" / "sourcemod" / "plugins" / "mapgen_director.smx").exists()


def test_a_director_request_without_the_plugin_in_the_image_fails(tmp_path: Path) -> None:
    source = tmp_path / "image"
    (source / "addons").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        pt.install_sourcemod(tmp_path / "server", source, director=True)
    with pytest.raises(FileNotFoundError):
        pt.install_sourcemod(tmp_path / "server", tmp_path / "none", director=True)


def test_the_director_round_gets_its_wave_seconds_in_the_plugin_config(tmp_path: Path) -> None:
    source = image_with_director(tmp_path)
    root = tmp_path / "server"
    assert pt.install_sourcemod(root, source, director=True, wave_seconds=45)
    config = root / "insurgency" / "cfg" / "sourcemod" / "mapgen_director.cfg"
    assert "mapgen_director_wave_seconds 45\n" in config.read_text()
    plugin = (SOURCEMOD / "mapgen_director.sp").read_text()
    assert 'CreateConVar("mapgen_director_wave_seconds", "30"' in plugin
    assert 'AutoExecConfig(false, "mapgen_director")' in plugin


def test_the_director_waves_never_respawn_the_puppet() -> None:
    plugin = (SOURCEMOD / "mapgen_director.sp").read_text()
    reinforcement = re.search(r"bool IsReinforcement\(int client\)(.*?)\n}", plugin, re.S)
    assert reinforcement is not None
    assert "client != g_leader" in reinforcement.group(1)
    waves = re.search(r"Action Timer_Wave\(Handle timer\)(.*?)\n}", plugin, re.S)
    assert waves is not None
    assert waves.group(1).count("IsReinforcement(client)") == 2
    assert "SDKCall(g_forceRespawn, client)" in waves.group(1)


def test_the_director_round_gets_its_cache_charge_options_in_the_plugin_config(tmp_path: Path) -> None:
    source = image_with_director(tmp_path)
    root = tmp_path / "server"
    assert pt.install_sourcemod(root, source, director=True, cache_range=250, cache_seconds=7)
    text = (root / "insurgency" / "cfg" / "sourcemod" / "mapgen_director.cfg").read_text()
    assert "mapgen_director_cache_range 250\n" in text
    assert "mapgen_director_cache_seconds 7\n" in text
    plugin = (SOURCEMOD / "mapgen_director.sp").read_text()
    # The ConVars' defaults and bounds are the build options' defaults and limits.
    assert re.search(r'"mapgen_director_cache_range", "300",\s*"[^"]*", _, true, 50\.0, true, 2000\.0\)', plugin)
    assert re.search(r'"mapgen_director_cache_seconds", "10",\s*"[^"]*", _, true, 1\.0, true, 120\.0\)', plugin)


def director_function(source: str, signature: str) -> str:
    body = re.search(rf"{re.escape(signature)}\n{{(.*?)\n}}", source, re.S)
    assert body is not None, signature
    return body.group(1)


def test_a_puppet_round_loads_the_director_in_charge_only_mode_with_the_build_cache_options(
    tmp_path: Path,
) -> None:
    source = image_with_director(tmp_path)
    (source / "addons" / "sourcemod" / "plugins" / "disabled" / "mapgen_puppet.smx").write_bytes(b"p")
    root = tmp_path / "server"
    plugin = root / "insurgency" / "addons" / "sourcemod" / "plugins" / "mapgen_director.smx"
    config = root / "insurgency" / "cfg" / "sourcemod" / "mapgen_director.cfg"

    assert pt.install_sourcemod(root, source, puppets=True, cache_range=250, cache_seconds=7)
    assert plugin.read_bytes() == b"d"
    text = config.read_text()
    assert "mapgen_director_charge_only 1\n" in text
    assert "mapgen_director_cache_range 250\n" in text
    assert "mapgen_director_cache_seconds 7\n" in text

    # A director round with puppets keeps the full director; the engine check's runs load none.
    assert pt.install_sourcemod(root, source, director=True, puppets=True)
    assert "mapgen_director_charge_only 0\n" in config.read_text()
    assert pt.install_sourcemod(root, source, puppets=True, puppet_charges=False)
    assert not plugin.exists()


def test_the_director_in_charge_only_mode_makes_no_leader_and_no_waves() -> None:
    plugin = (SOURCEMOD / "mapgen_director.sp").read_text()
    assert re.search(r'"mapgen_director_charge_only", "0",\s*"[^"]*", _, true, 0\.0, true, 1\.0\)', plugin)
    # The leader is placed (and made) only by Timer_PlaceLeader, which only these two events start.
    assert plugin.count("CreateTimer(MOVE_DELAY, Timer_PlaceLeader") == 2
    for event in ("Event_RoundStart", "Event_StageDone"):
        body = director_function(plugin, f"public void {event}(Event event, const char[] name, bool dontBroadcast)")
        assert re.search(r"if \(!ChargeOnly\(\)\)\s*{\s*CreateTimer\(MOVE_DELAY, Timer_PlaceLeader", body), event
    place = director_function(plugin, "public Action Timer_PlaceLeader(Handle timer)")
    assert place.lstrip().startswith("if (ChargeOnly() ||")
    assert "EnsureLeader()" in place
    assert plugin.count("CreateFakeClient(LEADER_NAME)") == 1
    waves = director_function(plugin, "public Action Timer_Wave(Handle timer)")
    assert waves.lstrip().startswith("if (ChargeOnly() ||")


def test_the_director_in_charge_only_mode_lets_a_puppet_plant_the_charge() -> None:
    plugin = (SOURCEMOD / "mapgen_director.sp").read_text()
    charge = director_function(plugin, "public Action Timer_Charge(Handle timer)")
    assert "!CanPlantCharge(client) || !IsPlayerAlive(client) || !NearCache(client, cache)" in charge
    assert "IsReinforcement(" not in charge
    can_plant = director_function(plugin, "bool CanPlantCharge(int client)")
    branch = re.search(r"if \(ChargeOnly\(\)\)\s*{(.*?)}", can_plant, re.S)
    assert branch is not None
    # Every living Security fake client: the puppets are fake clients and are not the leader.
    assert "IsFakeClient(client)" in branch.group(1)
    assert "GetClientTeam(client) == SECURITY_TEAM" in branch.group(1)
    assert "g_leader" not in branch.group(1)
    assert can_plant.rstrip().endswith("return IsReinforcement(client);")
    puppet = (SOURCEMOD / "mapgen_puppet.sp").read_text() + (SOURCEMOD / "mapgen_seating.inc").read_text()
    assert "CreateFakeClient(" in puppet


def test_the_plugin_asks_the_game_whether_each_living_puppet_is_a_bot_and_never_sets_the_flag() -> None:
    puppet = "".join(path.read_text() for path in sorted(SOURCEMOD.glob("mapgen_*")) if path.suffix != ".txt")
    # Only the director writes a client's flags, to clear the flag on its own leader.
    assert re.findall(r"SetEntityFlags\(.*;", puppet) == [
        "SetEntityFlags(g_leader, GetEntityFlags(g_leader) & ~FAKECLIENT_FLAG);"
    ]
    assert not re.search(r"SetEntProp\([^;]*m_fFlags", puppet)
    plugin = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    log = _function_body(plugin, "void LogBotFlag(int client)")
    assert "answer = SDKCall(g_isBot, client) ? 1 : 0;" in log
    assert '"mapgen_puppet bot_flag uid=%d bot=%d flags=%d t=%.2f"' in log
    timer = _function_body(plugin, "public Action Timer_Diagnostic(Handle timer)")
    assert timer.index("!IsPlayerAlive(client)") < timer.index("LogBotFlag(client);")
    assert "g_botFlag[client] = BOT_FLAG_UNLOGGED;" in _function_body(plugin, "void ResetCommand(int client)")


def test_in_charge_only_mode_a_planted_charge_waits_for_its_fuse_and_then_blasts_whoever_is_near() -> None:
    plugin = (SOURCEMOD / "mapgen_director.sp").read_text()
    assert re.search(r'"mapgen_director_cache_fuse", "10",\s*"[^"]*", _, true, 1\.0, true, 60\.0\)', plugin)
    assert re.search(
        r'"mapgen_director_cache_blast_radius", "600",\s*"[^"]*", _, true, 100\.0, true, 3000\.0\)', plugin
    )
    charge = director_function(plugin, "public Action Timer_Charge(Handle timer)")
    # A planted fuse is checked before any new planter, and only the fuse's own cache is blown.
    fuse = re.search(r"if \(g_fuseEnd >= 0\.0\)\s*{(.*?)\n    }", charge, re.S)
    assert fuse is not None
    assert charge.index("if (g_fuseEnd >= 0.0)") < charge.index("for (int client = 1;")
    assert re.search(r"if \(EntRefToEntIndex\(g_fuseCache\) == cache\)\s*{\s*BlowFuse\(cache, now\);", fuse.group(1))
    # In charge-only mode the planter plants; it no longer blasts at once.
    assert re.search(
        r"if \(ChargeOnly\(\)\)\s*{\s*PlantCharge\(cache, client, now\);\s*return Plugin_Continue;", charge
    )
    plant = director_function(plugin, "void PlantCharge(int cache, int client, float now)")
    assert "g_fuseEnd = now + fuse;" in plant
    assert "Call_StartForward(g_chargePlanted);" in plant
    assert "BlastCache(" not in plant
    assert 'new GlobalForward("MapgenDirector_OnChargePlanted", ET_Ignore,' in plugin
    # The fuse is a timer, not a wait for the puppets: when it ends the cache is blasted, with no
    # test of who stands near it.
    blow = director_function(plugin, "void BlowFuse(int cache, float now)")
    assert re.search(r"if \(now < g_fuseEnd\)\s*{\s*return;\s*}", blow)
    assert "BlastCache(cache, planter);" in blow
    assert "NearCache(" not in blow
    assert "IsPlayerAlive(" not in blow
    assert "mapgen_director cache_charge stage=%d bot=%d t=%.2f" in blow
    # Every stage end and round start drops a planted fuse.
    forget = director_function(plugin, "void ForgetCharges()")
    assert "g_fuseEnd = -1.0;" in forget


def test_in_bot_mode_the_charge_still_blasts_the_cache_at_once() -> None:
    plugin = (SOURCEMOD / "mapgen_director.sp").read_text()
    charge = director_function(plugin, "public Action Timer_Charge(Handle timer)")
    # After the charge-only branch, the planter's cache is blasted in the same timer call.
    bot_mode = charge[charge.index("PlantCharge(cache, client, now);") :]
    assert re.search(
        r'LogToGame\("mapgen_director cache_charge stage=%d bot=%d t=%\.2f", g_stage, GetClientUserId\(client\), now\);'
        r"\s*BlastCache\(cache, client\);",
        bot_mode,
    )
    # Outside charge-only mode nothing ever plants a fuse.
    assert re.search(r"if \(ChargeOnly\(\)\)\s*{\s*PlantCharge\(cache, client, now\);", charge)
    assert plugin.count("PlantCharge(cache, client, now)") == 1
    assert plugin.count("g_fuseEnd = now") == 1


def test_the_puppet_plugin_sends_the_planted_charge_to_the_brain_until_the_cache_is_destroyed() -> None:
    puppet = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    receiver = director_function(
        puppet, "public void MapgenDirector_OnChargePlanted(float x, float y, float z, float radius, float fuse)"
    )
    assert "g_chargeUntil = GetGameTime() + fuse + CHARGE_GRACE;" in receiver
    assert 'HookEvent("object_destroyed", Event_ObjectDestroyed' in puppet
    destroyed = director_function(
        puppet, "public void Event_ObjectDestroyed(Event event, const char[] name, bool dontBroadcast)"
    )
    assert "g_chargeUntil = -1.0;" in destroyed
    start = director_function(
        puppet, "public void Event_RoundStart(Event event, const char[] name, bool dontBroadcast)"
    )
    assert "g_chargeUntil = -1.0;" in start
    add = director_function(puppet, "void AddCharge(JSONObject request)")
    assert 'request.SetNull("charge");' in add
    assert 'charge.Set("position", v);' in add
    assert 'charge.SetFloat("radius", g_chargeRadius);' in add
    step = director_function(puppet, "public Action Timer_Step(Handle timer)")
    assert "AddCharge(request);" in step
    # The forward's arguments are the ones the director pushes, in order.
    director = (SOURCEMOD / "mapgen_director.sp").read_text()
    pushed = re.findall(
        r"Call_PushFloat\((\w+(?:\[\d\])?)\);",
        director_function(director, "void PlantCharge(int cache, int client, float now)"),
    )
    assert pushed == ["position[0]", "position[1]", "position[2]", "radius", "fuse"]


def test_both_plugins_blast_the_cache_with_the_one_shared_helper() -> None:
    director = (SOURCEMOD / "mapgen_director.sp").read_text()
    telemetry = (SOURCEMOD / "mapgen_telemetry.sp").read_text()
    shared = (SOURCEMOD / "mapgen_cache.inc").read_text()
    for plugin in (director, telemetry):
        assert '#include "mapgen_cache.inc"' in plugin
        assert "BlastCache(cache, " in plugin
        assert "SDKHooks_TakeDamage" not in plugin
    assert "SDKHooks_TakeDamage(cache, attacker, attacker, CacheBlastDamage(), DMG_BLAST);" in shared
    assert "#define CACHE_MIN_DAMAGE 10000.0" in shared


def test_the_charge_is_planted_only_by_a_living_security_bot_never_the_puppet() -> None:
    plugin = (SOURCEMOD / "mapgen_director.sp").read_text()
    charge = re.search(r"Action Timer_Charge\(Handle timer\)(.*?)\n}", plugin, re.S)
    assert charge is not None
    assert "!CanPlantCharge(client) || !IsPlayerAlive(client) || !NearCache(client, cache)" in charge.group(1)
    assert "BlastCache(cache, client)" in charge.group(1)
    # Outside charge-only mode a planter is a reinforcement bot, which is never the leader.
    can_plant = re.search(r"bool CanPlantCharge\(int client\)(.*?)\n}", plugin, re.S)
    assert can_plant is not None
    assert can_plant.group(1).rstrip().endswith("return IsReinforcement(client);")
    reinforcement = re.search(r"bool IsReinforcement\(int client\)(.*?)\n}", plugin, re.S)
    assert reinforcement is not None
    assert "client != g_leader" in reinforcement.group(1)


def test_director_places_the_leader_on_the_nav_area_the_worker_wrote() -> None:
    source = (SOURCEMOD / "mapgen_director.sp").read_text()
    assert 'BuildPath(Path_SM, path, sizeof(path), "data/mapgen_leader_spots.txt")' in source
    assert "mapgen_director leader_area stage=%d area=%d length=%.1f" in source
    assert "SpotOfStage(g_stage)" in source


def test_the_worker_writes_the_file_the_director_reads() -> None:
    assert LEADER_SPOTS_FILE.as_posix() == "addons/sourcemod/data/mapgen_leader_spots.txt"


def _function_body(source: str, signature: str) -> str:
    start = source.index(signature)
    return source[start : source.index("\n}\n", start)]


@pytest.mark.parametrize(
    "signature",
    [
        "public void OnClientDisconnect(int client)",
        "public void Event_RoundEnd(",
        "void ForgetEscorts()",
    ],
)
def test_director_drops_kept_action_addresses_when_a_bot_leaves_or_a_round_ends(signature: str) -> None:
    source = (SOURCEMOD / "mapgen_director.sp").read_text()
    assert "ForgetActions();" in _function_body(source, signature)


def test_the_teleport_command_moves_only_live_security_bots_and_leaves_out_the_puppet() -> None:
    source = (SOURCEMOD / "mapgen_telemetry.sp").read_text()
    body = source[source.index("public Action Command_Teleport") : source.index("public void OnMapEnd")]
    assert "GetClientTeam(client) == TEAM_SECURITY" in body
    assert "#define TEAM_SECURITY 2" in source
    assert "IsFakeClient(client)" in body
    assert "!IsLeader(client)" in body
    assert "IsPlayerAlive(client)" in body
    # The fourth argument only limits the ring's radius; it never names a player.
    assert "float limit = RING_MAX_RADIUS;" in body
    assert "radius = limit;" in body


def test_the_teleport_command_removes_the_insurgents_that_stand_in_the_zone_first() -> None:
    source = (SOURCEMOD / "mapgen_telemetry.sp").read_text()
    body = source[source.index("public Action Command_Teleport") : source.index("public void OnMapEnd")]
    assert body.index("ClearInsurgentsFromZone(centre);") < body.index("TeleportEntity(")
    clearing = source[source.index("void ClearInsurgentsFromZone") : source.index("// A dedicated server's console")]
    assert "GetClientTeam(client) != TEAM_INSURGENTS" in clearing
    assert "ForcePlayerSuicide(client);" in clearing
    assert "#define TEAM_INSURGENTS 3" in source


def test_the_puppet_plugin_is_loaded_only_for_puppet_rounds(tmp_path: Path) -> None:
    source = tmp_path / "sm"
    disabled = source / pt.SOURCEMOD_PLUGINS / "disabled"
    disabled.mkdir(parents=True)
    (source / "addons").mkdir(exist_ok=True)
    (disabled / pt.PUPPET_PLUGIN).write_bytes(b"puppet")
    (disabled / pt.DIRECTOR_PLUGIN).write_bytes(b"d")
    root = tmp_path / "server"
    plugin = root / pt.GAME / pt.SOURCEMOD_PLUGINS / pt.PUPPET_PLUGIN

    assert pt.install_sourcemod(root, source, puppets=True)
    assert plugin.read_bytes() == b"puppet"
    assert pt.install_sourcemod(root, source)
    assert not plugin.exists()


def test_a_puppet_round_without_the_plugin_in_the_image_fails_before_the_round(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        pt.install_sourcemod(tmp_path / "server", tmp_path / "none", puppets=True)


def test_the_puppet_config_of_one_round_does_not_change_the_others(tmp_path: Path) -> None:
    main = tmp_path / "server"
    pt.write_puppet_config(main, 6, "http://127.0.0.1:27080/step")
    other = pt.clone_for_round(main, 2)
    pt.write_puppet_config(other, 6, "http://127.0.0.1:27081/step")

    assert "27080/step" in (main / pt.GAME / pt.PUPPET_CONFIG).read_text()
    assert "27081/step" in (other / pt.GAME / pt.PUPPET_CONFIG).read_text()
    assert "mapgen_puppet_count 6" in (other / pt.GAME / pt.PUPPET_CONFIG).read_text()


def test_a_round_with_puppets_needs_only_insurgent_bots() -> None:
    counts = pt.BotCounts(entered=2, teams={pt.INSURGENT: 2})
    assert counts.missing_team() == pt.SECURITY
    assert counts.missing_team(puppets=True) is None
    assert pt.BotCounts(entered=0, teams={}).missing_team(puppets=True) == pt.INSURGENT


def test_the_puppets_are_created_once_the_config_is_executed_before_any_round_starts() -> None:
    source = puppet_source()
    configs = _function_body(source, "public void OnConfigsExecuted()")
    assert "CreateTimer(CREATE_RETRY, Timer_CreatePuppets, _, TIMER_REPEAT | TIMER_FLAG_NO_MAPCHANGE);" in configs
    timer = _function_body(source, "public Action Timer_CreatePuppets(Handle timer)")
    assert "if (EnsurePuppets())" in timer
    assert "return Plugin_Stop;" in timer
    ensure = _function_body(source, "bool EnsurePuppets()")
    assert "int client = CreateFakeClient(name_);" in ensure
    # Puppets are made in one place only, so no hook can make them later than the timer does.
    assert source.count("CreateFakeClient(") == 1


def test_the_setup_timer_keeps_putting_the_puppets_on_security_until_the_first_round_starts() -> None:
    source = puppet_source()
    timer = _function_body(source, "public Action Timer_CreatePuppets(Handle timer)")
    # Only a live round stops the timer: a puppet the game leaves off Security is put back on it.
    stop = timer.index("return Plugin_Stop;")
    assert "if (g_roundLive)" in timer[:stop]
    assert timer.count("return Plugin_Stop;") == 1
    assert timer.index("if (EnsurePuppets())") < timer.index("SeatPuppets();")
    assert "SeatPuppets();" in _function_body(source, "public void Event_RoundStart(")


def test_each_puppet_in_the_game_and_off_security_is_put_on_security_then_spawned() -> None:
    seat = _function_body(puppet_source(), "bool SeatPuppets()")
    in_game = seat.index("if (!IsClientInGame(client))")
    change = seat.index("ChangeClientTeam(client, SECURITY_TEAM);")
    fallback = seat.index('FakeClientCommand(client, "jointeam %d", SECURITY_TEAM);')
    spawn = seat.index("SpawnPuppet(client, age);", fallback)
    assert in_game < change < fallback < spawn
    # The fallback runs only when the team change left the puppet off Security.
    assert "if (GetClientTeam(client) != SECURITY_TEAM)" in seat[change:fallback]
    assert "if (team == want && !PuppetSpawned(client))" in seat[fallback:spawn]
    # Coop keeps every puppet on Security, so no puppet asks for another team.
    plugin = "".join(path.read_text() for path in sorted(SOURCEMOD.glob("mapgen_*")) if path.suffix in {".sp", ".inc"})
    assert re.findall(r"ChangeClientTeam\(client, (\w+)\)", plugin) == ["SECURITY_TEAM"]
    assert re.findall(r'"jointeam %d", (\w+)\)', plugin) == ["SECURITY_TEAM"]


def _plugin_files() -> str:
    return "".join(path.read_text() for path in sorted(SOURCEMOD.glob("mapgen_*")) if path.suffix in {".sp", ".inc"})


def test_the_insurgent_puppet_count_is_its_own_convar_and_security_keeps_mapgen_puppet_count() -> None:
    source = puppet_source()
    start = _function_body(source, "public void OnPluginStart()")
    assert (
        'g_count = CreateConVar("mapgen_puppet_count", "0", "Number of Security puppets", _, true, 0.0, true,'
        " float(MAX_PUPPETS));" in start
    )
    assert (
        'g_insurgentCount = CreateConVar("mapgen_puppet_insurgent_count", "0", "Number of Insurgent puppets", _,'
        " true, 0.0, true, float(MAX_PUPPETS));" in start
    )
    wanted_on = _function_body(source, "int WantedOn(int team)")
    assert "int security = g_count.IntValue;" in wanted_on
    assert "int insurgents = g_insurgentCount.IntValue;" in wanted_on
    # The two counts together never pass the size of the puppet list.
    assert "if (security + insurgents > MAX_PUPPETS)" in wanted_on
    assert "insurgents = MAX_PUPPETS - security;" in wanted_on
    assert "return WantedOn(SECURITY_TEAM) + WantedOn(INSURGENT_TEAM);" in _function_body(source, "int PuppetsWanted()")
    # Both the setup timer and the round start ask for the puppets of both teams.
    assert "if (PuppetsWanted() == 0 || !ServerReady())" in _function_body(
        source, "public Action Timer_CreatePuppets(Handle timer)"
    )
    assert "int wanted = PuppetsWanted();" in _function_body(source, "public void Event_RoundStart(")
    assert "g_count.IntValue" not in _function_body(source, "public Action Timer_CreatePuppets(Handle timer)")


def test_each_puppet_is_made_for_a_team_and_keeps_it_when_the_list_is_compacted() -> None:
    source = puppet_source()
    ensure = _function_body(source, "bool EnsurePuppets()")
    first = ensure.index("int team = NextPuppetTeam();")
    loop = ensure.index("while (team != 0)")
    record = ensure.index("g_puppetTeam[g_puppetCount] = team;")
    grow = ensure.index("g_puppetCount++;")
    again = ensure.index("team = NextPuppetTeam();", grow)
    assert first < loop < record < grow < again
    # Security is filled first, so the measurement and fire-control puppets keep their places in the list.
    following = _function_body(source, "int NextPuppetTeam()")
    security = following.index("if (PuppetsOn(SECURITY_TEAM) < WantedOn(SECURITY_TEAM))")
    insurgents = following.index("if (PuppetsOn(INSURGENT_TEAM) < WantedOn(INSURGENT_TEAM))")
    assert security < insurgents < following.index("return 0;")
    assert "if (g_puppetTeam[i] == team)" in _function_body(source, "int PuppetsOn(int team)")
    assert "g_puppetTeam[i] = g_puppetTeam[g_puppetCount - 1];" in _function_body(source, "void ForgetPuppet(int i)")
    team_of = _function_body(source, "int PuppetTeam(int client)")
    assert "return g_puppetTeam[i];" in team_of
    assert team_of.rstrip().endswith("return 0;")
    assert "return PuppetTeam(client) != 0;" in _function_body(source, "bool IsPuppet(int client)")


def test_an_insurgent_puppet_is_forced_onto_the_insurgents_and_only_a_puppet_is() -> None:
    source = puppet_source()
    seat = _function_body(source, "bool SeatPuppets()")
    # The wanted team is the puppet's own, read from the puppet list, before the loop moves on.
    want = seat.index("int want = g_puppetTeam[i];")
    assert want < seat.index("i++;", want) < seat.index("if (from == want)")
    security = seat.index("if (want == SECURITY_TEAM)")
    change = seat.index("ChangeClientTeam(client, SECURITY_TEAM);")
    other = seat.index("else", change)
    force = seat.index("ForceInsurgent(client, result, sizeof(result));")
    log = seat.index('SetupLog("mapgen_puppet seat uid=%d in_game=1')
    assert security < change < other < force < log
    # The team change and `jointeam` of Security never run for an Insurgent puppet.
    assert 'FakeClientCommand(client, "jointeam %d", SECURITY_TEAM);' in seat[security:other]
    # The forced change is called from nowhere else, and is the plugin's only SDKCall to it.
    plugin = _plugin_files()
    assert plugin.count("ForceInsurgent(") == 2
    assert plugin.count("g_forceChangeTeam, ") == 1
    forced = _function_body(source, "void ForceInsurgent(int client, char[] result, int size)")
    missing = forced.index("if (g_forceChangeTeam == null)")
    no_gamedata = forced.index('strcopy(result, size, "no_gamedata");')
    call = forced.index("SDKCall(g_forceChangeTeam, client, INSURGENT_TEAM);")
    assert missing < no_gamedata < forced.index("return;") < call
    assert forced.index('strcopy(result, size, "force_change_team");') > call
    # The seat line's result holds the longest value.
    assert "char result[24];" in seat
    assert len("force_change_team") < 24


def test_the_forced_team_change_is_prepared_from_the_gamedata_with_one_int_argument() -> None:
    start = _function_body(puppet_source(), "public void OnPluginStart()")
    prepare = start.index('PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSPlayer::ForceChangeTeam")')
    assert start.rindex("StartPrepSDKCall(SDKCall_Player);", 0, prepare) > start.index("CINSPlayer::ForceRespawn")
    block = start[prepare : start.index("}", prepare)]
    assert block.count("PrepSDKCall_AddParameter(") == 1
    assert "PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);" in block
    assert "g_forceChangeTeam = EndPrepSDKCall();" in block
    games = Keyvalues.parse((SOURCEMOD / "mapgen_director.games.txt").read_text())
    signatures = games.find_key("Games").find_key("insurgency").find_key("Signatures")
    entry = signatures.find_key("CINSPlayer::ForceChangeTeam")
    assert entry["library"] == "server"
    assert entry["linux"] == "@_ZN10CINSPlayer15ForceChangeTeamEi"


def test_each_observation_names_the_puppet_s_team_and_its_contacts_are_sorted_by_that_team() -> None:
    source = puppet_source()
    observe = _function_body(source, "JSONObject Observe(int client, float t)")
    assert 'observation.SetInt("team", PuppetTeam(client));' in observe
    # The request's own team stays Security: a reader without per-observation teams reads it as before.
    assert 'request.SetInt("team", SECURITY_TEAM);' in _function_body(source, "public Action Timer_Step(Handle timer)")
    contacts = _function_body(source, "void AddContacts(JSONObject observation, int puppet)")
    ally = contacts.index("if (team == PuppetTeam(puppet))")
    assert ally < contacts.index("allies.Push(contact);") < contacts.index("enemies.Push(contact);")
    assert "if (team == SECURITY_TEAM)" not in contacts


def test_the_setup_keeps_spawning_a_puppet_on_security_until_the_game_spawned_it_in_a_confirmed_slot() -> None:
    source = puppet_source()
    seat = _function_body(source, "bool SeatPuppets()")
    on_security = seat.index("if (from == want)")
    change = seat.index("ChangeClientTeam(client, SECURITY_TEAM);")
    branch = seat[on_security:change]
    # A puppet on Security is not done until it is ready: it is spawned and keeps the timer going.
    assert "if (!PuppetSpawned(client))" in branch
    assert branch.index("seated = false;") < branch.index("SpawnPuppet(client, age);") < branch.index("continue;")
    # Ready means a confirmed slot, a spawn the game made, and alive; alive alone is not enough.
    ready = _function_body(source, "bool PuppetSpawned(int client)")
    assert "return SlotConfirmed(client) && g_spawned[client] && IsPlayerAlive(client);" in ready
    assert 'HookEvent("player_spawn", Event_PlayerSpawn, EventHookMode_Post);' in source
    spawned = _function_body(source, "public void Event_PlayerSpawn(")
    assert "int want = PuppetTeam(client);" in spawned
    assert "g_spawned[client] = want != 0 && GetClientTeam(client) == want;" in spawned
    death = _function_body(source, "public void Event_PlayerDeath(")
    assert death.index("g_spawned[victim] = false;") < death.index("return;")
    assert "g_spawned[client] = false;" in _function_body(source, "void ForgetSquad(int client)")
    # Only the pregame timer and the round start set puppets up, so a puppet killed in a round stays dead.
    assert source.count("SeatPuppets();") == 2
    assert "SeatPuppets();" in _function_body(source, "public Action Timer_CreatePuppets(Handle timer)")
    assert "SeatPuppets();" in _function_body(source, "public void Event_RoundStart(")
    assert "if (g_roundLive)" in _function_body(source, "public Action Timer_CreatePuppets(Handle timer)")


def test_a_slot_counts_only_when_the_pick_event_and_the_netprops_read_back_the_chosen_slot() -> None:
    source = puppet_source()
    confirmed = _function_body(source, "bool SlotConfirmed(int client)")
    # Nothing chosen is never a slot, whatever the netprops read (their unset value is 0, 0).
    assert confirmed.index("if (g_chosenSquad[client] < 0 || g_chosenSlot[client] < 0)") < confirmed.index(
        "return false;"
    )
    assert (
        "if (g_pickedSquad[client] != g_chosenSquad[client] || g_pickedSlot[client] != g_chosenSlot[client])"
        in confirmed
    )
    assert "NetpropSquad(client, squad, slot);" in confirmed
    assert "return squad == g_chosenSquad[client] && slot == g_chosenSlot[client];" in confirmed
    netprop = _function_body(source, "void NetpropSquad(int client, int &squad, int &slot)")
    assert 'squad = GetEntProp(resource, Prop_Send, "m_iSquad", _, client);' in netprop
    assert 'slot = GetEntProp(resource, Prop_Send, "m_iSquadSlot", _, client);' in netprop
    # The game's own record of a pick is one half of the read-back.
    assert 'HookEvent("player_pick_squad", Event_PlayerPickSquad, EventHookMode_Post);' in source
    pick = _function_body(source, "public void Event_PlayerPickSquad(")
    assert 'g_pickedSquad[client] = event.GetInt("squad");' in pick
    assert 'g_pickedSlot[client] = event.GetInt("squad_slot");' in pick
    # The netprops are never read as a slot anywhere else.
    assert source.count('"m_iSquad", _, client') == 1
    assert source.count('"m_iSquadSlot", _, client') == 1
    for name in ("g_chosenSquad[client] = -1;", "g_chosenSlot[client] = -1;", "g_pickedSquad[client] = -1;"):
        assert name in _function_body(source, "void ForgetSquad(int client)")


def test_each_puppet_joins_its_own_free_slot_and_gets_its_kit_and_spawn_only_after_the_read_back() -> None:
    source = puppet_source()
    spawn = _function_body(source, "void SpawnPuppet(int client, float age)")
    # The squad step runs whenever the slot is not confirmed: no puppet is taken as already seated.
    check = spawn.index("if (!SlotConfirmed(client))")
    join = spawn.index("else if (!JoinFreeSlot(client))")
    kit = spawn.index('FakeClientCommand(client, "inventory_confirm");')
    respawn = spawn.index("SDKCall(g_forceRespawn, client);")
    assert check < join < kit < respawn
    # The kit and the spawn wait for the read-back.
    assert spawn[join:kit].rstrip().endswith("if (SlotConfirmed(client))\n    {")
    assert "has_slot" not in source
    # The game's spawn runs for a puppet the game has not spawned and made alive.
    assert "if (g_spawned[client] && IsPlayerAlive(client))" in spawn[kit:respawn]
    # Each puppet always asks for a slot itself, through joinsquad, never one the netprops imply.
    free = _function_body(source, "bool JoinFreeSlot(int client)")
    reset = free.index("g_chosenSquad[client] = -1;")
    taken = free.index("if (SlotTaken(client, candidate / SLOT_SEARCH, candidate % SLOT_SEARCH))")
    command = free.index('FakeClientCommand(client, "joinsquad %d %d", g_chosenSquad[client], g_chosenSlot[client]);')
    assert reset < taken < command
    assert free.index("g_chosenSquad[client] = candidate / SLOT_SEARCH;") < command
    assert free.index("g_squadTry[client] = (candidate + 1) % total;") < command
    # A slot is free when no other player of the puppet's team holds it and no other puppet asked for it.
    taken_body = _function_body(source, "bool SlotTaken(int client, int squad, int slot)")
    assert "int team = GetClientTeam(client);" in taken_body
    assert "other == client || !IsClientInGame(other) || GetClientTeam(other) != team" in taken_body
    assert "HeldSlot(other, otherSquad, otherSlot);" in taken_body
    assert "if (otherSquad == squad && otherSlot == slot)" in taken_body
    held = _function_body(source, "void HeldSlot(int client, int &squad, int &slot)")
    assert held.index("squad = g_chosenSquad[client];") < held.index("squad = g_pickedSquad[client];")
    assert "NetpropSquad" not in held


def test_a_puppet_whose_read_back_does_not_match_tries_again_on_the_next_tick() -> None:
    spawn = _function_body(puppet_source(), "void SpawnPuppet(int client, float age)")
    squad_step = spawn[spawn.index("if (!SlotConfirmed(client))") : spawn.index("char inventory[16];")]
    # A pick the game made for the chosen slot waits for the netprops; any other mismatch joins again.
    assert "bool picked = g_chosenSquad[client] >= 0 && g_pickedSquad[client] == g_chosenSquad[client]" in squad_step
    assert "&& g_pickedSlot[client] == g_chosenSlot[client];" in squad_step
    assert squad_step.index("if (picked)") < squad_step.index('"wait_netprop"') < squad_step.index("JoinFreeSlot")
    assert 'strcopy(joined, sizeof(joined), SlotConfirmed(client) ? "joined" : "mismatch");' in squad_step
    # Each setup tick calls the squad step again for a puppet that is not ready.
    seat = _function_body(puppet_source(), "bool SeatPuppets()")
    assert seat.count("SpawnPuppet(client, age);") == 2


def test_each_spawn_attempt_logs_the_values_read_back_and_the_position() -> None:
    spawn = _function_body(puppet_source(), "void SpawnPuppet(int client, float age)")
    line = (
        'SetupLog("mapgen_puppet squad uid=%d team=%d chosen_squad=%d chosen_slot=%d result=%s squad=%d slot=%d'
        " netprop_squad=%d netprop_slot=%d inventory=%s spawn=%s alive=%d spawned=%d x=%.1f y=%.1f z=%.1f"
        ' age=%.2f",'
    )
    assert line in spawn
    # The line is written on every attempt, after every step, whatever the steps did.
    log = spawn.index(line)
    assert log > spawn.index("SDKCall(g_forceRespawn, client);")
    assert spawn[log:].count("}") == 0
    assert "return" not in spawn
    # The values are read after the steps, from the game, not from what the plugin asked for.
    assert spawn.index("NetpropSquad(client, netSquad, netSlot);") > spawn.index("SDKCall(g_forceRespawn, client);")
    assert spawn.index("GetClientAbsOrigin(client, position);") < log
    args = spawn[log + len(line) :]
    assert (
        "GetClientUserId(client), GetClientTeam(client), g_chosenSquad[client], g_chosenSlot[client], joined," in args
    )
    assert (
        "g_pickedSquad[client], g_pickedSlot[client], netSquad, netSlot, inventory, spawn, IsPlayerAlive(client),"
        in (args)
    )
    assert "g_spawned[client], position[0], position[1], position[2], age);" in args


def test_the_puppet_setup_lines_go_to_the_console_as_well_as_the_game_log() -> None:
    source = puppet_source()
    setup = _function_body(source, "void SetupLog(")
    assert 'LogToGame("%s", line);' in setup
    assert 'PrintToServer("%s", line);' in setup
    for line in (
        "mapgen_puppet created uid=%d",
        "mapgen_puppet unsupported reason=puppet_create",
        "mapgen_puppet waiting processing=%d insurgents=%d",
        "mapgen_puppet seat uid=%d in_game=0 connected=%d from=-1 team=-1 result=not_in_game"
        " squad=-1 slot=-1 netprop_squad=-1 netprop_slot=-1 alive=0 age=%.2f",
        "mapgen_puppet seat uid=%d in_game=0 connected=%d from=-1 team=-1 result=recreate"
        " squad=-1 slot=-1 netprop_squad=-1 netprop_slot=-1 alive=0 age=%.2f",
        "mapgen_puppet seat uid=%d in_game=1 connected=%d from=%d team=%d result=%s squad=%d slot=%d"
        " netprop_squad=%d netprop_slot=%d alive=%d age=%.2f",
        "mapgen_puppet squad uid=%d team=%d chosen_squad=%d chosen_slot=%d result=%s squad=%d slot=%d"
        " netprop_squad=%d netprop_slot=%d inventory=%s spawn=%s alive=%d spawned=%d x=%.1f y=%.1f z=%.1f age=%.2f",
        "mapgen_puppet start count=%d",
        "mapgen_puppet unsupported reason=no_gamedata",
        "mapgen_puppet puppet uid=%d team=%d alive=%d t=%.2f",
    ):
        assert f'SetupLog("{line}"' in source
        assert f'LogToGame("{line}"' not in source


def test_the_setup_timer_creates_puppets_only_once_the_server_runs_and_an_insurgent_is_in_game() -> None:
    source = puppet_source()
    timer = _function_body(source, "public Action Timer_CreatePuppets(Handle timer)")
    gate = timer.index("if (PuppetsWanted() == 0 || !ServerReady())")
    assert gate < timer.index("if (EnsurePuppets())")
    assert "return Plugin_Continue;" in timer[gate : timer.index("if (EnsurePuppets())")]
    ready = _function_body(source, "bool ServerReady()")
    assert "bool processing = IsServerProcessing();" in ready
    assert "GetClientTeam(client) == INSURGENT_TEAM" in ready
    # An Insurgent puppet is not the sign that the server takes clients: only the game's own players count.
    assert "IsClientInGame(client) && !IsPuppet(client) && GetClientTeam(client) == INSURGENT_TEAM" in ready
    assert "if (processing && insurgents > 0)" in ready
    # A server that is not ready says why each second, so a stalled setup is never silent.
    assert ready.index("return true;") < ready.index('SetupLog("mapgen_puppet waiting')


def test_a_puppet_not_in_game_after_the_wait_is_kicked_and_made_again() -> None:
    source = puppet_source()
    assert "#define PUPPET_JOIN_SECONDS 5.0" in source
    seat = _function_body(source, "bool SeatPuppets()")
    not_in_game = seat.index("if (!IsClientInGame(client))")
    wait = seat.index("if (age < PUPPET_JOIN_SECONDS)")
    waiting_line = seat.index("result=not_in_game")
    recreate_line = seat.index("result=recreate")
    forget = seat.index("ForgetPuppet(i);")
    kick = seat.index("KickClient(client,")
    assert not_in_game < wait < waiting_line < recreate_line < forget < kick
    assert "float age = now - g_puppetCreated[i];" in seat
    # The forgotten slot is filled from EnsurePuppets on the next attempt, with a new name.
    ensure = _function_body(source, "bool EnsurePuppets()")
    assert "g_puppetCreated[g_puppetCount] = GetGameTime();" in ensure
    assert '"mapgen_puppet_%d", g_puppetsMade' in ensure
    forget_body = _function_body(source, "void ForgetPuppet(int i)")
    assert "g_puppetCreated[i] = g_puppetCreated[g_puppetCount - 1];" in forget_body


def test_every_setup_attempt_on_a_puppet_off_security_logs_its_state_and_the_result() -> None:
    seat = _function_body(puppet_source(), "bool SeatPuppets()")
    lines = [line for line in seat.splitlines() if "SetupLog(" in line]
    assert len(lines) == 3
    for line in lines:
        assert 'SetupLog("mapgen_puppet seat uid=%d in_game=' in line
        assert "connected=%d" in line
        assert "team=" in line
        assert "result=" in line
    # Each branch that does not seat a puppet logs before it moves on.
    skip = seat.index("result=not_in_game")
    assert skip < seat.index("continue;", skip)
    join = seat.index("result=%s")
    assert seat.index('strcopy(result, sizeof(result), "jointeam");') < join
    assert seat.index("int team = GetClientTeam(client);") < join


def test_a_round_start_skips_a_puppet_that_is_not_in_game() -> None:
    round_start = _function_body(puppet_source(), "public void Event_RoundStart(")
    assert round_start.index("if (!IsClientInGame(client))") < round_start.index("if (!IsPlayerAlive(client))")


def test_a_round_start_keeps_the_same_puppets_and_adds_only_missing_ones() -> None:
    source = puppet_source()
    ensure = _function_body(source, "bool EnsurePuppets()")
    # It makes a puppet only while a team has fewer than it asked for.
    assert "while (team != 0)" in ensure
    assert "return 0;" in _function_body(source, "int NextPuppetTeam()")
    assert "g_puppetCount = 0" not in ensure
    round_start = _function_body(source, "public void Event_RoundStart(")
    assert "EnsurePuppets();" in round_start
    assert "g_puppetCount = 0" not in round_start
    assert "CreateFakeClient" not in round_start
    # Only a new map, which kicks every fake client, forgets the puppets.
    assert source.count("\n    g_puppetCount = 0;") == 1
    assert "g_puppetCount = 0;" in _function_body(source, "public void OnMapStart()")


def test_a_command_for_a_player_that_is_not_a_puppet_is_skipped_without_failing_the_answer() -> None:
    source = puppet_source()
    apply = _function_body(source, "int ApplyCommand(")
    not_puppet = apply.index("if (client == 0 || !IsPuppet(client))")
    assert apply[not_puppet:].split("}", 1)[0].strip().endswith("return COMMAND_NOT_PUPPET;")
    answer = _function_body(source, "public void OnAnswer(")
    assert "== COMMAND_BAD && bad < 0" in answer
    assert "COMMAND_NOT_PUPPET" not in answer
    # Only a bad command keeps the answer from counting as good.
    assert answer.index("if (bad >= 0)") < answer.index("g_lastAnswer = GetGameTime();")


def test_every_failed_answer_is_counted_and_logged_at_most_once_per_game_second() -> None:
    source = puppet_source()
    assert "#define FAILURE_LOG_SECONDS 1.0" in source
    failed = _function_body(source, "void AnswerFailed(")
    assert failed.index("g_failures++;") < failed.index("if (GetGameTime() - g_lastFailureLog < FAILURE_LOG_SECONDS)")
    assert "mapgen_puppet answer_failed reason=%s status=%d detail=%s failures=%d t=%.2f" in failed
    assert failed.index("LogToGame(") < failed.index("g_failures = 0;")
    # No state outside the rate limit may hide a failure after the first one.
    assert "g_failing" not in source
    answer = _function_body(source, "public void OnAnswer(")
    assert 'Format(detail, sizeof(detail), "command_%d.%s", bad, badField);' in answer
    for reason in ("status", "schema_version", "no_commands", "bad_command"):
        assert f'AnswerFailed("{reason}", ' in answer


def test_each_puppet_logs_its_command_and_its_run_command_input_once_per_game_second() -> None:
    source = puppet_source()
    assert "#define DIAGNOSTIC_SECONDS 1.0" in source
    start = _function_body(source, "public void OnPluginStart()")
    assert "CreateTimer(DIAGNOSTIC_SECONDS, Timer_Diagnostic, _, TIMER_REPEAT);" in start
    diagnostic = _function_body(source, "public Action Timer_Diagnostic(Handle timer)")
    assert (
        "mapgen_puppet input uid=%d move=%s stance=%s aim=%s fire=%d muzzle_err=%.1f steer_err=%.1f fire_cone=%.1f "
        "usercmds=%d runcmds=%d buttons=%d "
        "vel=%.1f,%.1f,%.1f angles=%.1f,%.1f read_vel=%.1f,%.1f,%.1f read_angles=%.1f,%.1f "
        "weapon=%s clip=%d shots=%d sprint=%d t=%.2f" in diagnostic
    )
    assert "g_runCmds[client] = 0;" in diagnostic
    assert "g_userCmds[client] = 0;" in diagnostic
    run = _function_body(source, "public Action OnPlayerRunCmd(")
    # The record is taken after the last change to the input, so it is what the engine gets.
    tail = run[run.index("buttons |= TriggerButtons(client, fire);") :]
    for record in (
        "g_runCmds[client]++;",
        "g_setButtons[client] = buttons;",
        "g_setVel[client] = vel;",
        "g_setAngles[client] = angles;",
    ):
        assert record in tail
    assert tail.rstrip().endswith("return Plugin_Changed;")


def test_run_command_sets_the_view_the_move_input_and_the_buttons_of_the_held_command() -> None:
    run = _function_body(puppet_source(), "public Action OnPlayerRunCmd(")
    for line in (
        "angles = view;",
        "vel[0] = ahead * MOVE_INPUT;",
        "vel[1] = side * MOVE_INPUT;",
        "buttons |= INS_FORWARD;",
        "buttons |= TriggerButtons(client, fire);",
        "return Plugin_Changed;",
    ):
        assert line in run


def test_the_plugin_page_documents_the_puppet_setup_lines() -> None:
    page = (SOURCEMOD / "README.md").read_text()
    assert "`mapgen_puppet created uid=U`" in page
    assert "`mapgen_puppet waiting processing=P insurgents=N`" in page
    assert (
        "`mapgen_puppet seat uid=U in_game=I connected=C from=F team=T result=R squad=S slot=L"
        " netprop_squad=NS netprop_slot=NL alive=A age=G`" in page
    )
    assert (
        "`mapgen_puppet squad uid=U team=T chosen_squad=Q chosen_slot=N result=R squad=S slot=L"
        " netprop_squad=NS netprop_slot=NL inventory=I spawn=P alive=A spawned=W x=X y=Y z=Z age=G`" in page
    )
    assert "`mapgen_puppet puppet uid=U team=T alive=A t=S`" in page
    assert "server console" in page


def test_the_puppet_protocol_page_documents_the_puppet_log_lines() -> None:
    page = (ROOT / "docs" / "dev" / "puppet-protocol.md").read_text()
    assert "`mapgen_puppet answer_failed reason=R status=S detail=D failures=F t=T`" in page
    assert (
        "`mapgen_puppet input uid=U move=M stance=S aim=A fire=F muzzle_err=ME steer_err=SE fire_cone=FC"
        " usercmds=C runcmds=N buttons=B vel=X,Y,Z angles=P,Y"
        " read_vel=VX,VY,VZ read_angles=RP,RY weapon=W clip=K shots=H sprint=R t=T`" in page
    )
    assert (
        "mapgen_puppet shot uid=U weapon=W clip_before=A clip_after=B sprint=R target=G los=L muzzle_hit=M"
        " muzzle_offset=O muzzle_err=E range=D find_muzzle_false=F0 find_muzzle_true=F1 t=S" in page
    )
    assert "mapgen_puppet wall_hit uid=U weapon=W pos=X,Y,Z eye=X,Y,Z view=P,Y t=S" in page
    assert (
        "mapgen_puppet bullet_hit uid=U weapon=W victim=V victim_team=T damage=D pos=X,Y,Z eye=X,Y,Z view=P,Y t=S"
        in page
    )
    assert "`mapgen_puppet wall_done uid=U weapon=W stance=P shots=N`" in page
    assert "mapgen_puppet steer uid=U target=A muzzle_err=ME steer_err=SE fire_cone=FC range=D since=S t=T" in page
    assert "mapgen_puppet hit uid=U victim=V victim_team=T damage=D hitgroup=G weapon=W t=S" in page


def test_each_living_puppet_gets_one_user_command_run_every_game_frame() -> None:
    source = puppet_source()
    start = _function_body(source, "public void OnPluginStart()")
    assert 'PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CBasePlayer::ProcessUsercmds")' in start
    # The command, then the command count, the total, the dropped packets and the paused flag.
    params = start[start.index('"CBasePlayer::ProcessUsercmds"') :]
    for parameter in (
        "PrepSDKCall_AddParameter(SDKType_String, SDKPass_Pointer);",
        "PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);",
        "PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);",
    ):
        assert parameter in params
    assert params.count("PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);") == 3
    frame = _function_body(source, "public void OnGameFrame()")
    assert "for (int i = 0; i < g_puppetCount; i++)" in frame
    assert "IsClientInGame(client) && IsPlayerAlive(client)" in frame
    assert "SDKCall(g_processUsercmds, client, g_userCmd, 1, 1, 0, false);" in frame
    assert "g_userCmds[client]++;" in frame
    # No usercmd outside a live round or without the call.
    head = frame[: frame.index("for (int i = 0;")]
    assert "!g_roundLive" in head
    assert "g_processUsercmds == null" in head
    # The command the game copies holds a fresh command number and the current tick; the rest is
    # zero and OnPlayerRunCmd fills it from the brain's command.
    assert "WriteCommandInt(USERCMD_COMMAND_NUMBER, g_commandNumber);" in frame
    assert "WriteCommandInt(USERCMD_TICK_COUNT, GetGameTickCount());" in frame


def test_the_user_command_symbol_is_in_the_gamedata() -> None:
    games = Keyvalues.parse((SOURCEMOD / "mapgen_director.games.txt").read_text())
    signature = (
        games.find_key("Games").find_key("insurgency").find_key("Signatures").find_key("CBasePlayer::ProcessUsercmds")
    )
    assert signature["linux"] == "@_ZN11CBasePlayer15ProcessUsercmdsEP8CUserCmdiiib"
    assert signature["library"] == "server"


def test_a_round_without_the_user_command_call_logs_it_as_unsupported() -> None:
    round_start = _function_body(puppet_source(), "public void Event_RoundStart(")
    assert 'SetupLog("mapgen_puppet unsupported reason=no_usercmd_gamedata");' in round_start
    page = (SOURCEMOD / "README.md").read_text()
    assert "`no_usercmd_gamedata`" in page


def test_the_velocity_and_view_are_read_back_after_the_command_ran() -> None:
    source = puppet_source()
    post = _function_body(source, "public void OnPlayerRunCmdPost(")
    assert "!IsPuppet(client)" in post
    assert 'GetEntPropVector(client, Prop_Data, "m_vecAbsVelocity", g_readVel[client]);' in post
    assert "GetClientEyeAngles(client, g_readAngles[client]);" in post
    diagnostic = _function_body(source, "public Action Timer_Diagnostic(Handle timer)")
    for value in (
        "g_readVel[client][0], g_readVel[client][1], g_readVel[client][2]",
        "g_readAngles[client][0], g_readAngles[client][1]",
    ):
        assert value in diagnostic


def test_a_measurement_run_creates_its_puppet_without_waiting_for_insurgents_or_server_frames() -> None:
    source = puppet_source()
    ready = _function_body(source, "bool ServerReady()")
    measuring = ready.index("if (Measuring())")
    # The measurement map has no nav mesh, so no Insurgent bot joins and the server runs no frames
    # until the puppet is in it: the check returns before it reads either.
    assert "return true;" in ready[measuring : ready.index("}", measuring)]
    assert measuring < ready.index("IsServerProcessing()")
    assert measuring < ready.index("INSURGENT_TEAM")
    assert measuring < ready.index('SetupLog("mapgen_puppet waiting')
    # The normal mode still waits for both.
    assert "if (processing && insurgents > 0)" in ready
    timer = _function_body(source, "public Action Timer_CreatePuppets(Handle timer)")
    assert timer.index("ServerReady()") < timer.index("EnsurePuppets()")


def test_a_measurement_run_logs_its_start_and_a_puppet_it_cannot_create() -> None:
    puppet = puppet_source()
    ensure = _function_body(puppet, "bool EnsurePuppets()")
    failed = ensure.index("if (client == 0)")
    create_failed = ensure[failed : ensure.index("return false;", failed)]
    assert "if (Measuring())" in create_failed
    assert 'SetupLog("mapgen_puppet measure_failed reason=puppet_create");' in create_failed
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    begin = _function_body(measure, "void MeasureBegin(int client)")
    assert 'SetupLog("mapgen_puppet measure_start uid=%d tries=%d' in begin
    readme = (SOURCEMOD / "README.md").read_text()
    assert "`mapgen_puppet measure_failed reason=puppet_create`" in readme


def test_a_measurement_with_no_try_ends_its_run_at_once() -> None:
    begin = _function_body((SOURCEMOD / "mapgen_measure.inc").read_text(), "void MeasureBegin(int client)")
    no_tries = begin[begin.index("if (g_measureTries == 0)") :]
    failed = no_tries.index('LogToGame("mapgen_puppet measure_failed uid=%d reason=no_stations steps=%s"')
    assert failed < no_tries.index('LogToGame("mapgen_puppet measure_done uid=%d tries=0"')


def _measure_source() -> str:
    return (SOURCEMOD / "mapgen_measure.inc").read_text()


def _jump_act(run: str) -> str:
    start = run.index("if (g_tryKind[t] == MEASURE_JUMP)")
    return run[start : run.index("if (g_tryKind[t] == MEASURE_MANTLE)", start)]


def test_the_measurement_jump_starts_standing_with_jump_released() -> None:
    run = _function_body(
        _measure_source(), "Action MeasureRunCmd(int client, int &buttons, float vel[3], float angles[3])"
    )
    # Every command starts with jump cleared, so the settle never holds it and the act's press is new.
    cleared = run.index("buttons &= ~(")
    assert "INS_JUMP" in run[cleared : run.index(";", cleared)]
    assert cleared < run.index("if (g_measureState == MEASURE_SETTLE)")
    settle = run[
        run.index("if (g_measureState == MEASURE_SETTLE)") : run.index("float elapsed = now - g_measureSince;")
    ]
    assert "bool ducking = (GetEntityFlags(client) & FL_DUCKING) != 0;" in settle
    assert "bool ready = onGround && !ducking && now - g_measureSince >= MEASURE_SETTLE_SECONDS;" in settle
    # The standing height that the apex is measured from is taken when the act starts.
    assert "g_measureStart = origin;" in settle


def test_the_measurement_jump_is_pressed_for_a_tap_then_released() -> None:
    measure = _measure_source()
    assert re.search(r"^#define MEASURE_JUMP_PRESS_SECONDS 0\.1$", measure, re.MULTILINE)
    jump = _jump_act(
        _function_body(measure, "Action MeasureRunCmd(int client, int &buttons, float vel[3], float angles[3])")
    )
    press = jump.index("if (g_measureStep == 0 && elapsed < MEASURE_JUMP_PRESS_SECONDS)")
    release = jump.index("else if (g_measureStep == 0)")
    assert "buttons |= INS_JUMP;" in jump[press:release]
    landed = jump.index("else if ((onGround")
    assert "g_measureStep = 1;" in jump[release:landed]
    assert "INS_JUMP" not in jump[release:]
    assert 'apex=%.2f", map, uid, g_measureTop - g_measureStart[2]' in jump


def test_the_measurement_apex_and_jump_ticks_are_read_after_each_command_ran() -> None:
    post = _function_body(puppet_source(), "public void OnPlayerRunCmdPost(int client, int buttons)")
    assert "MeasureRunCmdPost(client);" in post
    body = _function_body(_measure_source(), "void MeasureRunCmdPost(int client)")
    assert "if (origin[2] > g_measureTop)" in body
    assert 'GetEntPropVector(client, Prop_Data, "m_vecVelocity", velocity);' in body
    assert (
        "mapgen_puppet measure_tick uid=%d try=%d t=%.3f buttons=%d rise=%.2f vz=%.1f"
        " on_ground=%d ducking=%d stamina=%.1f" in body
    )
    assert "origin[2] - g_measureStart[2], velocity[2]" in body
    assert "(flags & FL_ONGROUND) != 0, (flags & FL_DUCKING) != 0, stamina" in body
    assert "g_tryKind[g_measureTry] != MEASURE_JUMP" in body


def test_a_measured_weapon_is_given_into_a_free_slot_and_made_active_before_the_reload() -> None:
    measure = _measure_source()
    run = _function_body(measure, "Action MeasureRunCmd(int client, int &buttons, float vel[3], float angles[3])")
    teleport = run[
        run.index("if (g_measureState == MEASURE_TELEPORT)") : run.index("if (g_measureState == MEASURE_SETTLE)")
    ]
    order = [
        "MeasureStripWeapons(client);",
        "GivePlayerItem(client, g_tryWeapon[t]);",
        "EquipPlayerWeapon(client, weapon);",
        'MeasureLogStep(client, g_tryWeapon[t], "switch", MeasureSwitch(client, weapon));',
    ]
    assert [teleport.index(step) for step in order] == sorted(teleport.index(step) for step in order)
    strip = _function_body(measure, "void MeasureStripWeapons(int client)")
    assert "RemovePlayerItem(client, weapon);" in strip
    assert 'AcceptEntityInput(weapon, "Kill");' in strip
    settle = run[
        run.index("if (g_measureState == MEASURE_SETTLE)") : run.index("float elapsed = now - g_measureSince;")
    ]
    # The switch is called again until the weapon is active, and the active weapon is logged before timing.
    retry = settle.index("if (!active && now >= g_measureNextSwitch)")
    assert 'MeasureLogStep(client, g_tryWeapon[t], "switch", MeasureSwitch(client, weapon));' in settle[retry:]
    equip = settle.index('"mapgen_puppet measure_equip uid=%d weapon=%s active=%s"')
    assert "MeasureActiveWeapon(client, held, sizeof(held));" in settle[:equip]
    assert equip < settle.index("g_measureState = MEASURE_ACT;")
    fail = _function_body(measure, "void MeasureFail(int client, const char[] reason)")
    assert "weapon=%s active=%s reason=%s" in fail


_MEASURE_RUN = "Action MeasureRunCmd(int client, int &buttons, float vel[3], float angles[3])"
RELOAD_LINE = (
    '"mapgen_puppet measure reload map=%s uid=%d weapon=%s kind=%s seconds=%.3f clip_after=%d full=%d'
    ' first=%.3f last=%.3f end=%.3f ended=%d"'
)


def test_the_puppet_switches_weapons_with_the_game_s_weapon_switch_not_a_use_command() -> None:
    measure = _measure_source()
    # A "use" command never made a given weapon active on the puppet; the game's own switch does.
    assert 'FakeClientCommand(client, "use' not in measure
    prepare = _function_body(measure, "void MeasurePrepareSwitch()")
    assert 'new GameData("sdkhooks.games")' in prepare
    assert 'PrepSDKCall_SetFromConf(conf, SDKConf_Virtual, "Weapon_Switch")' in prepare
    params = [
        "PrepSDKCall_AddParameter(SDKType_CBaseEntity, SDKPass_Pointer);",
        "PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);",
        "PrepSDKCall_SetReturnInfo(SDKType_Bool, SDKPass_Plain);",
        "g_weaponSwitch = EndPrepSDKCall();",
    ]
    assert [prepare.index(p) for p in params] == sorted(prepare.index(p) for p in params)
    switch = _function_body(measure, "int MeasureSwitch(int client, int weapon)")
    assert "if (g_weaponSwitch == null || weapon <= 0 || !IsValidEntity(weapon))" in switch
    assert "return SDKCall(g_weaponSwitch, client, weapon, 0) ? weapon : -1;" in switch
    start = _function_body(puppet_source(), "public void OnPluginStart()")
    assert "MeasurePrepareSwitch();" in start
    # SourceMod ships the offset for Insurgency in the gamedata this call loads.
    readme = (SOURCEMOD / "README.md").read_text()
    assert "`Weapon_Switch`" in readme
    assert "`switch` (`CBasePlayer::Weapon_Switch`" in readme


def test_the_measurement_starts_only_with_the_puppet_spawned_armed_unfrozen_and_the_round_running() -> None:
    measure = _measure_source()
    run = _function_body(measure, _MEASURE_RUN)
    gate = run.index("if (!MeasureReady(client, reason, sizeof(reason)))")
    assert gate < run.index("MeasureWait(client, reason);") < run.index("MeasureBegin(client);")
    # m_iGameState is 3 in preround, while the players are frozen, and 4 once the round runs.
    assert re.search(r"^#define MEASURE_GAME_STATE_RUNNING 4$", measure, re.MULTILINE)
    ready = _function_body(measure, "bool MeasureReady(int client, char[] reason, int size)")
    checks = [
        "if (!PuppetSpawned(client))",
        'else if (GameRules_GetProp("m_iGameState") != MEASURE_GAME_STATE_RUNNING)',
        "else if ((flags & FL_FROZEN) != 0 || GetEntityMoveType(client) == MOVETYPE_NONE)",
        'else if (GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") <= 0)',
    ]
    assert [ready.index(check) for check in checks] == sorted(ready.index(check) for check in checks)
    assert ready.count("return true;") == 1
    assert ready.index("return true;") > ready.index(checks[-1])


def test_a_waiting_measurement_puppet_runs_the_normal_spawn_and_kit_steps_again() -> None:
    wait = _function_body(_measure_source(), "void MeasureWait(int client, const char[] reason)")
    spawn = wait.index('if (StrEqual(reason, "not_spawned"))')
    kit = wait.index('else if (StrEqual(reason, "no_weapon"))')
    assert "SpawnPuppet(client, PuppetAge(client));" in wait[spawn:kit]
    rekit = wait[kit:]
    assert rekit.index('FakeClientCommand(client, "inventory_confirm");') < rekit.index("ForceRespawnPuppet(client)")
    assert wait.index("if (now - g_measureKit >= MEASURE_KIT_SECONDS)") < spawn
    assert (
        "mapgen_puppet measure_wait uid=%d reason=%s action=%s alive=%d weapon=%s flags=%d frozen=%d"
        " movetype=%d game_state=%d" in wait
    )
    puppet = puppet_source()
    assert "SDKCall(g_forceRespawn, client);" in _function_body(puppet, "bool ForceRespawnPuppet(int client)")


def test_measure_start_logs_alive_weapon_flags_and_movetype() -> None:
    begin = _function_body(_measure_source(), "void MeasureBegin(int client)")
    assert (
        "mapgen_puppet measure_start uid=%d tries=%d alive=%d weapon=%s flags=%d frozen=%d on_ground=%d"
        " movetype=%d game_state=%d" in begin
    )
    assert "MeasureActiveWeapon(client, held, sizeof(held));" in begin
    assert "(flags & FL_FROZEN) != 0" in begin
    assert "(flags & FL_ONGROUND) != 0" in begin
    assert "view_as<int>(GetEntityMoveType(client))" in begin


def test_every_measuring_command_writes_its_view_to_the_player() -> None:
    run = _function_body(_measure_source(), _MEASURE_RUN)
    view = run.index("TeleportEntity(client, NULL_VECTOR, angles, NULL_VECTOR);")
    assert run.index("angles[2] = 0.0;") < view
    assert view < run.index("if (client != g_measureClient || g_measureState == MEASURE_DONE)")


def test_the_plugin_readme_lists_the_measurement_diagnostic_lines() -> None:
    readme = (SOURCEMOD / "README.md").read_text()
    for line in (
        "`mapgen_puppet measure_tick uid=U try=N t=T buttons=B rise=H vz=V on_ground=G ducking=D stamina=S`",
        "`mapgen_puppet measure_equip uid=U weapon=W active=A`",
        "`mapgen_puppet measure_failed uid=U kind=K weapon=W active=A reason=R`",
        "`mapgen_puppet measure_start uid=U tries=N alive=L weapon=A flags=F frozen=Z on_ground=G movetype=M"
        " game_state=S`",
        "`mapgen_puppet measure_wait uid=U reason=R action=C alive=L weapon=A flags=F frozen=Z movetype=M"
        " game_state=S`",
    ):
        assert line in readme


def test_run_command_writes_the_view_to_the_player_before_the_move_is_put_in_its_frame() -> None:
    run = _function_body(puppet_source(), "public Action OnPlayerRunCmd(")
    # The game copies a fake client's old view over the command's angles unless the player has the view too.
    teleport = run.index("TeleportEntity(client, NULL_VECTOR, view, NULL_VECTOR);")
    assert run.index("RunIntent(client, origin, eye, view, dx, dy, input);") < teleport
    assert run.index("HeldCommandView(client, eye, dx, dy, view);") < teleport
    assert teleport < run.index("angles = view;") < run.index("float yaw = DegToRad(view[1]);")
    assert "float ahead = dx * Cosine(yaw) + dy * Sine(yaw);" in run
    assert "float side = dx * Sine(yaw) - dy * Cosine(yaw);" in run


def test_a_puppet_fires_only_at_a_living_enemy_in_sight() -> None:
    source = puppet_source()
    sight = _function_body(source, "bool EnemyInSight(int client, int userid)")
    for check in ("IsPlayerAlive(other)", "GetClientTeam(other) != GetClientTeam(client)", "Sees(client, other)"):
        assert check in sight
    intent = _function_body(source, "bool RunIntent(")
    assert (
        "return g_intentFire[client] && kind == AIM_AGENT && EnemyInSight(client, g_intentAimAgent[client])" in intent
    )
    run = _function_body(source, "public Action OnPlayerRunCmd(")
    assert "fire = fire && g_aimKind[client] == AIM_AGENT && EnemyInSight(client, g_aimAgent[client]);" in run


def test_a_stuck_puppet_jumps_and_steps_aside_and_logs_it() -> None:
    source = puppet_source()
    run = _function_body(source, "public Action OnPlayerRunCmd(")
    guard = run.index("jump = GuardStuck(client, ")
    assert guard < run.index("float yaw = DegToRad(view[1]);")
    assert run.index("buttons |= INS_JUMP;") > guard
    stuck = _function_body(source, "bool GuardStuck(int client, float wished, float &dx, float &dy)")
    assert "read >= STUCK_SPEED" in stuck
    assert "now - g_blockedSince[client] < STUCK_SECONDS" in stuck
    assert "g_recoverUntil[client] = now + RECOVER_SECONDS;" in stuck
    assert "mapgen_puppet stuck uid=%d side=%d x=%.1f y=%.1f z=%.1f t=%.2f" in stuck
    page = (ROOT / "docs" / "dev" / "puppet-protocol.md").read_text()
    assert "`mapgen_puppet stuck uid=U side=S x=X y=Y z=Z t=T`" in page


def test_the_plugin_names_players_by_userid_and_sorts_them_by_team_as_the_python_mirror_does() -> None:
    source = puppet_source()
    assert f"#define SECURITY_TEAM {SECURITY_TEAM}" in source
    assert f"#define INSURGENT_TEAM {INSURGENT_TEAM}" in source
    add = _function_body(source, "void AddContacts(JSONObject observation, int puppet)")
    assert 'contact.SetInt("id", GetClientUserId(other));' in add
    assert (
        add.index("if (team == PuppetTeam(puppet))")
        < add.index("allies.Push(contact);")
        < add.index("enemies.Push(contact);")
    )
    assert 'observation.SetInt("player", GetClientUserId(client));' in source
    intent = _function_body(source, "bool RunIntent(")
    assert "int other = GetClientOfUserId(g_intentAimAgent[client]);" in intent
    assert "SteerBarrel(client, eye, target, " in intent
    steer = _function_body(source, "void SteerBarrel(")
    assert "GetVectorAngles(direction, wanted);" in steer


def _mantle_branch() -> str:
    run = _function_body(_measure_source(), _MEASURE_RUN)
    start = run.index("if (g_tryKind[t] == MEASURE_MANTLE)")
    return run[start : run.index("int weapon = EntRefToEntIndex(g_measureWeapon);", start)]


def test_each_mantle_try_logs_its_start_and_end_position_vertical_and_forward_velocity() -> None:
    mantle = _mantle_branch()
    assert (
        "mantle map=%s uid=%d variant=%s height=%d start_x=%.1f start_y=%.1f start_z=%.1f end_x=%.1f"
        " end_y=%.1f end_z=%.1f on_ground=%d" in mantle
    )
    assert (
        "g_measureStart[0], g_measureStart[1],\n                g_measureStart[2], origin[0], origin[1], origin[2]"
        in (mantle)
    )
    assert 'LogToGame("mapgen_puppet measure mantle map=' in mantle
    assert 'LogToGame("mapgen_puppet measure_mantle_try uid=' in mantle
    assert (
        "mapgen_puppet measure_mantle_try uid=%d try=%d variant=%s height=%d step=%d t=%.3f jump_x=%.1f"
        " jump_vx=%.1f max_vx=%.1f end_vx=%.1f end_vz=%.1f rise=%.2f" in mantle
    )
    assert "velocity[0], velocity[2], g_measureTop - g_measureStart[2]" in mantle
    readme = (SOURCEMOD / "README.md").read_text()
    assert (
        "`mapgen_puppet measure_mantle_try uid=U try=N variant=V height=H step=P t=T jump_x=X jump_vx=J"
        " max_vx=M end_vx=E end_vz=Z rise=R`" in readme
    )


def test_a_mantle_try_runs_up_with_forward_held_then_jumps_and_stops_on_the_ledge_top() -> None:
    measure = _measure_source()
    for name, value in (
        ("MEASURE_LEDGE_AHEAD", LEDGE_AHEAD),
        ("MEASURE_LEDGE_SLACK", LEDGE_SLACK),
        ("MEASURE_HALF_WIDTH", HALF_WIDTH),
    ):
        found = re.search(rf"^#define {name} ([\d.]+)$", measure, re.MULTILINE)
        assert found is not None
        assert float(found.group(1)) == value
    mantle = _mantle_branch()
    # The face check and the height check both decide a stand, as the reader does.
    assert "origin[2] >= g_measureStart[2] + float(g_tryHeight[t]) - MEASURE_LEDGE_SLACK" in mantle
    assert "origin[0] >= g_measureStart[0] + MEASURE_LEDGE_AHEAD - MEASURE_HALF_WIDTH" in mantle
    assert "bool stood = onGround && onTop;" in mantle
    # Forward is sent on every tick, before any step: on the floor and in the air.
    forward = mantle.index("vel[0] = MOVE_INPUT;")
    assert mantle.index("buttons |= INS_FORWARD;") < mantle.index("if (g_measureStep == 0)")
    assert forward < mantle.index("if (g_measureStep == 0)")
    runup = mantle[
        mantle.index("if (g_measureStep == 0)") : mantle.index("if (g_tryVariant[t] == MEASURE_VARIANT_HOLD)")
    ]
    assert runup.index("if (origin[0] - g_measureStart[0] < MEASURE_MANTLE_RUNUP)") < runup.index(
        "buttons |= INS_JUMP;"
    )
    assert "return Plugin_Changed;" in runup[: runup.index("buttons |= INS_JUMP;")]
    assert re.search(r"^#define MEASURE_MANTLE_RUNUP ([\d.]+)$", measure, re.MULTILINE)


def test_a_crouch_mantle_try_taps_jump_then_holds_duck_from_the_apex() -> None:
    measure = _measure_source()
    begin = _function_body(measure, "void MeasureBegin(int client)")
    assert 'MeasureAdd(MEASURE_MANTLE, station, height, MEASURE_VARIANT_CROUCH, "");' in begin
    mantle = _mantle_branch()
    after_runup = mantle[mantle.index("if (g_tryVariant[t] == MEASURE_VARIANT_HOLD)") :]
    # Only the hold variant keeps jump held after the press; the crouch falls through to the steps.
    hold = after_runup[: after_runup.index("}")]
    assert "buttons |= INS_JUMP;" in hold
    rise = after_runup.index("if (g_measureStep == 1 && velocity[2] > 0.0)")
    apex = after_runup.index("else if (g_measureStep == 2 && velocity[2] <= 0.0)")
    duck = after_runup.index("if (g_measureStep == 3 && g_tryVariant[t] == MEASURE_VARIANT_CROUCH)")
    assert rise < apex < duck
    ducked = after_runup[duck:]
    assert ducked.index("buttons |= INS_DUCK;") < ducked.index("else if (g_measureStep == 3)")
    # Duck replaces the second jump: the crouch never presses jump after the apex.
    assert "buttons |= INS_JUMP;" not in ducked[: ducked.index("else if (g_measureStep == 3)")]
    readme = (SOURCEMOD / "README.md").read_text()
    assert "In the `crouch` try" in readme


def test_each_equip_step_is_checked_and_logged_and_the_first_weapon_is_given_back() -> None:
    measure = _measure_source()
    run = _function_body(measure, _MEASURE_RUN)
    teleport = run[
        run.index("if (g_measureState == MEASURE_TELEPORT)") : run.index("if (g_measureState == MEASURE_SETTLE)")
    ]
    for step in ('"strip", 0', '"give", weapon', '"equip", weapon', '"switch", MeasureSwitch(client, weapon)'):
        assert f"MeasureLogStep(client, g_tryWeapon[t], {step});" in teleport
    give = teleport.index("int weapon = GivePlayerItem(client, g_tryWeapon[t]);")
    logged = teleport.index('MeasureLogStep(client, g_tryWeapon[t], "give", weapon);')
    assert give < logged < teleport.index("if (weapon == -1)")
    log = _function_body(measure, "void MeasureLogStep(")
    assert "mapgen_puppet measure_equip_step uid=%d weapon=%s step=%s result=%d owner=%d active=%s" in log
    # The weapon the puppet began with is kept, and given back after every reload try, failed or not.
    begin = _function_body(measure, "void MeasureBegin(int client)")
    assert "strcopy(g_measureFirst, sizeof(g_measureFirst), held);" in begin
    after = _function_body(measure, "void MeasureNext(int client)")
    assert after.index("MeasureDropWeapon(client);") < after.index("MeasureRestoreWeapon(client);")
    assert "MeasureNext(client);" in _function_body(measure, "void MeasureFail(int client, const char[] reason)")
    restore = _function_body(measure, "void MeasureRestoreWeapon(int client)")
    owned = restore.index("int weapon = MeasureOwnedWeapon(client, g_measureFirst);")
    assert owned < restore.index("if (weapon == -1)") < restore.index("GivePlayerItem(client, g_measureFirst);")
    assert 'MeasureLogStep(client, g_measureFirst, "restore_give", weapon);' in restore
    assert 'MeasureLogStep(client, g_measureFirst, "restore_switch", MeasureSwitch(client, weapon));' in restore
    assert "mapgen_puppet measure_restore uid=%d weapon=%s result=%d active=%s" in restore
    readme = (SOURCEMOD / "README.md").read_text()
    assert "`mapgen_puppet measure_equip_step uid=U weapon=W step=S result=E owner=O active=A`" in readme
    assert "`mapgen_puppet measure_restore uid=U weapon=W result=E active=A`" in readme


def test_a_grenade_try_gives_one_throwable_of_reserve_before_it_draws_the_throwable() -> None:
    measure = _measure_source()
    run = _function_body(measure, _MEASURE_RUN)
    teleport = run[
        run.index("if (g_measureState == MEASURE_TELEPORT)") : run.index("if (g_measureState == MEASURE_SETTLE)")
    ]
    give = teleport.index("int weapon = GivePlayerItem(client, g_tryWeapon[t]);")
    branch = teleport.index("if (GrenadeKind(g_tryKind[t]))", give)
    fill = teleport.index("if (!GrenadeFillReserve(client, weapon))", branch)
    failed = teleport.index('MeasureFail(client, "no_ammo_type");', fill)
    logged = teleport.index('MeasureLogStep(client, g_tryWeapon[t], "reserve", weapon);', failed)
    assert give < branch < fill < failed < logged < teleport.index('"switch", MeasureSwitch(client, weapon)')
    grenade = (SOURCEMOD / "mapgen_grenade.inc").read_text()
    assert "#define MEASURE_GRENADE_RESERVE 1\n" in grenade
    body = _function_body(grenade, "bool GrenadeFillReserve(int client, int weapon)")
    typed = body.index("int type = MeasureAmmoType(client, weapon);")
    refused = body.index("if (type < 0)", typed)
    assert typed < refused < body.index("return false;", refused)
    assert body.index('SetEntProp(client, Prop_Send, "m_iAmmo", MEASURE_GRENADE_RESERVE, _, type);') > refused


def test_a_puppet_that_dies_in_a_try_is_respawned_and_its_step_ends_with_the_reason_died() -> None:
    puppet = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    death = _function_body(puppet, "public void Event_PlayerDeath(")
    assert 'event.GetString("weapon", cause, sizeof(cause));' in death
    assert death.index("MeasurePuppetDied(victim,") < death.index("if (victim == 0 || attacker == 0")
    grenade = (SOURCEMOD / "mapgen_grenade.inc").read_text()
    died = _function_body(grenade, "void MeasurePuppetDied(int client, const char[] cause)")
    # A death try kills the puppet on purpose and ends from its own timer.
    guard = died[: died.index("return;")]
    for condition in ("client != g_measureClient", "g_measureState == MEASURE_DONE", "== MEASURE_GRENADE_DEATH"):
        assert condition in guard
    logged = died.index("mapgen_puppet measure_died uid=%d kind=%d weapon=%s cause=%s seconds=%.4f detonated=%d")
    timer = died.index("CreateTimer(MEASURE_DEATH_RESPAWN_SECONDS, Timer_MeasureDied, GetClientUserId(client)")
    assert logged < timer
    end = _function_body(grenade, "public Action Timer_MeasureDied(Handle timer, int userid)")
    respawn = end.index("ForceRespawnPuppet(client);")
    drop = "g_stepAbort = !MeasureGoesOnAfterDeath("
    assert end.index("if (!IsPlayerAlive(client))") < respawn < end.index(drop)
    assert end.index(drop) < end.index('MeasureFail(client, "died");')
    readme = (SOURCEMOD / "README.md").read_text()
    assert "`mapgen_puppet measure_died uid=U kind=K weapon=W cause=C seconds=S detonated=D`" in readme


def test_a_death_try_counts_only_its_own_kill_as_planned() -> None:
    grenade = (SOURCEMOD / "mapgen_grenade.inc").read_text()
    died = _function_body(grenade, "void MeasurePuppetDied(int client, const char[] cause)")
    guard = died[: died.index("return;")]
    # A death in a death try before the plugin's kill (a fire still burning at the station while the
    # puppet is equipped) must end the step, or the dead puppet stalls the run.
    assert "(g_tryKind[g_measureTry] == MEASURE_GRENADE_DEATH && g_grenadeDeathAt >= 0.0)" in guard
    act = _function_body(grenade, "void GrenadeDeathAct(int client, int &buttons, float now)")
    assert act.index("g_grenadeDeathAt = now;") < act.index("ForcePlayerSuicide(client);")


def test_a_grenade_try_waits_for_a_clear_station_before_it_goes_there() -> None:
    measure = _measure_source()
    run = _function_body(measure, _MEASURE_RUN)
    teleport = run[run.index("if (g_measureState == MEASURE_TELEPORT)") :]
    wait = teleport.index("if (GrenadeWaitClear(client, now))")
    assert (
        wait < teleport.index("return Plugin_Changed;", wait) < teleport.index("TeleportEntity(client, g_tryStation[t]")
    )
    grenade = (SOURCEMOD / "mapgen_grenade.inc").read_text()
    body = _function_body(grenade, "bool GrenadeWaitClear(int client, float now)")
    assert "if (!GrenadeKind(g_tryKind[t]) && !ReloadPressThrows(t))" in body
    assert (
        "bool near = GrenadeNear(g_tryStation[t], false,"
        " ReloadPressThrows(t) ? RELOAD_PRESS_CLEAR : MEASURE_GRENADE_CLEAR);" in body
    )
    assert "if (near && waited < MEASURE_GRENADE_CLEAR_LIMIT)" in body
    assert body.index("if (near && waited < MEASURE_GRENADE_CLEAR_LIMIT)") < body.index(
        "mapgen_puppet measure_clear uid=%d weapon=%s seconds=%.4f clear=%d"
    )
    near = _function_body(
        grenade,
        "bool GrenadeNear(const float point[3], bool grenadesOnly = false, float radius = MEASURE_GRENADE_CLEAR)",
    )
    assert 'StrContains(name, "grenade_") != 0 && (grenadesOnly || !GrenadeFireName(name))' in near
    assert "GetVectorDistance(origin, point) <= radius" in near
    assert "g_grenadeClearSince = -1.0;" in _function_body(grenade, "void GrenadeAddTries()")
    readme = (SOURCEMOD / "README.md").read_text()
    assert "`mapgen_puppet measure_clear uid=U weapon=W seconds=S clear=C`" in readme


def test_a_detonation_at_the_map_origin_takes_the_grenade_position_or_stays_unknown() -> None:
    grenade = (SOURCEMOD / "mapgen_grenade.inc").read_text()
    detonated = _function_body(grenade, "void GrenadeDetonated(int client, float x, float y, float z)")
    zero = detonated.index("if (x == 0.0 && y == 0.0 && z == 0.0)")
    owned = detonated.index("int grenade = GrenadeOwned(client);", zero)
    known = detonated.index("g_grenadePointKnown = grenade != -1;", owned)
    read = detonated.index('GetEntPropVector(grenade, Prop_Send, "m_vecOrigin", g_grenadePoint);', known)
    assert zero < owned < known < read
    assert "g_grenadePointKnown = false;" in _function_body(grenade, "void GrenadeReset()")
    throw = _function_body(
        grenade, "void GrenadeThrowAct(int client, int &buttons, float now, const char[] map, int uid)"
    )
    assert "if (g_grenadeDetonateAt >= 0.0 && g_grenadePointKnown && g_grenadeReleaseAt >= 0.0)" in throw
    death = _function_body(grenade, "public Action Timer_GrenadeDeathEnd(Handle timer, int userid)")
    assert "if (detonated && g_grenadePointKnown)" in death


def test_the_cooked_throw_holds_past_the_release_and_ends_before_the_shortest_fuse() -> None:
    grenade = (SOURCEMOD / "mapgen_grenade.inc").read_text()
    match = re.search(r"float MEASURE_GRENADE_COOKS\[\] = \{([^}]*)\};", grenade)
    assert match is not None
    cooks = [float(c) for c in match.group(1).split(",")]
    # Measured in the game: the latest overhand release after the press (molotov, 2.1406 s) and the
    # earliest detonation after the press (anm14, 3.1875 s). A shorter cook is the uncooked throw.
    latest_release, earliest_detonation = 2.1406, 3.1875
    assert cooks[0] == 0.0
    assert all(latest_release < cook < earliest_detonation for cook in cooks[1:])
    assert len(cooks) == 2


def test_a_death_try_sees_the_fire_of_an_incendiary_that_burns_as_its_grenade() -> None:
    grenade = (SOURCEMOD / "mapgen_grenade.inc").read_text()
    death = _function_body(grenade, "public Action Timer_GrenadeDeathEnd(Handle timer, int userid)")
    burning = "bool burning = detonated && GrenadeNear(g_grenadePointKnown ? g_grenadePoint : g_grenadeBody, true);"
    assert burning in death
    assert "fire = GrenadeFires() > g_grenadeFiresBefore || burning ? 1 : 0;" in death
    near = _function_body(
        grenade,
        "bool GrenadeNear(const float point[3], bool grenadesOnly = false, float radius = MEASURE_GRENADE_CLEAR)",
    )
    assert 'StrContains(name, "grenade_") != 0 && (grenadesOnly || !GrenadeFireName(name))' in near


def test_a_reload_try_tops_up_the_reserve_and_presses_reload_once_the_weapon_is_ready() -> None:
    measure = _measure_source()
    run = _function_body(measure, _MEASURE_RUN)
    act = run[run.index("int weapon = EntRefToEntIndex(g_measureWeapon);", run.index("float elapsed")) :]
    press = act[act.index("if (g_measureStep == 0") :]
    # A weapon given after the kit was stripped comes with no reserve, so the game had nothing to load.
    reload = press[press.index("else if (g_measureStep == 2 && WeaponReady(weapon) && !InReload(weapon))") :]
    order = [
        "WeaponReady(weapon) && !InReload(weapon)",
        "if (g_tryVariant[t] != MEASURE_RELOAD_TACTICAL && clip != 0)",
        'MeasureFail(client, "not_empty");',
        "g_measureClipBefore = MeasureClip(weapon);",
        "MeasureFillReserve(client, weapon);",
        "g_measureReserveBefore = MeasureReserve(client, weapon);",
        "buttons |= INS_RELOAD;",
        "g_measureSince = now;",
        "g_measureRoundClip = g_measureClipBefore;",
    ]
    assert [reload.index(step) for step in order] == sorted(reload.index(step) for step in order)
    # The game empties the gun itself: the reload try never writes the clip. The aim-distance refill is
    # the only place that does, on purpose.
    clip_write = 'SetEntProp(weapon, Prop_Send, "m_iClip1"'
    assert clip_write not in run
    assert measure.count(clip_write) == _function_body(measure, "void MeasureWallAct(").count(clip_write) == 1
    ammo_type = _function_body(measure, "int MeasureAmmoType(int client, int weapon)")
    # m_iPrimaryAmmoType is one byte: masked, then bounds-checked against the m_iAmmo array.
    assert 'GetEntProp(weapon, Prop_Send, "m_iPrimaryAmmoType") & 0xFF' in ammo_type
    assert 'if (type >= GetEntPropArraySize(client, Prop_Send, "m_iAmmo"))' in ammo_type
    reserve = _function_body(measure, "int MeasureReserve(int client, int weapon)")
    assert 'GetEntProp(client, Prop_Send, "m_iAmmo", _, type)' in reserve
    fill = _function_body(measure, "void MeasureFillReserve(int client, int weapon)")
    assert 'SetEntProp(client, Prop_Send, "m_iAmmo", MEASURE_RESERVE_ROUNDS, _, type);' in fill


def test_every_reload_try_logs_the_ammo_read_before_and_after() -> None:
    measure = _measure_source()
    log = _function_body(measure, "void MeasureLogAmmo(int client)")
    assert (
        "mapgen_puppet measure_ammo uid=%d weapon=%s clip_before=%d clip_after=%d reserve_before=%d"
        " reserve_after=%d in_reload=%d" in log
    )
    fail = _function_body(measure, "void MeasureFail(int client, const char[] reason)")
    assert fail.index("MeasureLogAmmo(client);") < fail.index("mapgen_puppet measure_failed")
    run = _function_body(measure, _MEASURE_RUN)
    done = run.index(RELOAD_LINE)
    assert "MeasureLogAmmo(client);" in run[run.index("float elapsed") : done]
    readme = (SOURCEMOD / "README.md").read_text()
    assert (
        "`mapgen_puppet measure_ammo uid=U weapon=W clip_before=C clip_after=D reserve_before=R"
        " reserve_after=S in_reload=L`" in readme
    )


def test_a_weapon_try_holds_the_trigger_and_logs_its_fire_cycle_before_the_reload() -> None:
    measure = _measure_source()
    run = _function_body(measure, _MEASURE_RUN)
    act = run[run.index("int weapon = EntRefToEntIndex(g_measureWeapon);", run.index("float elapsed")) :]
    order = [
        "g_measureMagazine = MeasureMaxClip(weapon);",
        "buttons |= INS_ATTACK1;",
        "g_measureShot = now;",
        'GetEntPropFloat(weapon, Prop_Send, "m_flNextPrimaryAttack") - g_measureShot',
        '"mapgen_puppet measure fire map=%s uid=%d weapon=%s magazine=%d cycle=%.4f mode=%s shots=%d"',
        "buttons |= INS_RELOAD;",
        '"mapgen_puppet measure reload_round map=%s uid=%d weapon=%s seconds=%.4f"',
        RELOAD_LINE,
    ]
    assert [act.index(step) for step in order] == sorted(act.index(step) for step in order)
    # The cycle is read only once the clip dropped: the shot left the gun.
    fired = act.index("clip < g_measureLastClip")
    assert fired < act.index("m_flNextPrimaryAttack")


def _reload_watch() -> str:
    """The part of the measuring command that runs after the reload press."""
    run = _function_body(_measure_source(), _MEASURE_RUN)
    return run[run.index("buttons |= INS_RELOAD;") :]


def test_a_reload_try_ends_only_once_the_weapon_left_the_reload_with_a_loaded_clip() -> None:
    watch = _reload_watch()
    # Insurgency drops the clip to 0 when a magazine reload starts and fills it at the end, so the
    # clip changing alone is not the end of the reload.
    assert "clip != 0" not in watch
    end = re.search(
        r"else if \(g_measureEndAt < 0\.0 && clip > 0 && g_measureRises > 0\).*"
        r"bool ended = g_measureEndAt >= 0\.0 && WeaponReady\(weapon\);.*"
        r"if \(ended \|\| \(roundByRound && elapsed >= MEASURE_RELOAD_SECONDS\)\)",
        watch,
        re.DOTALL,
    )
    assert end is not None
    done = watch.index(RELOAD_LINE, end.end())
    assert "MeasureNext(client);" in watch[done:]
    # A weapon whose clip rose more than once loads round by round. Every weapon gives the time to
    # the end of its reload.
    assert "bool roundByRound = g_measureRises > 1;" in watch
    # A rise counts from the lowest clip since the last rise: a tactical reload starts with rounds
    # left and drops them to 0 before the new magazine goes in.
    assert "bool dropped = clip >= 0 && clip < g_measureRoundClip;" in watch
    lowest = watch.index("if (dropped)")
    assert lowest < watch.index("g_measureRoundClip = clip;") < watch.index("else if (clip > g_measureRoundClip)")
    assert "float seconds = ended ? g_measureEndAt - g_measureSince : elapsed;" in watch
    assert "if (g_measureRises == 0)\n            {\n                g_measureFirstRound = elapsed;" in watch
    seconds = re.search(r"#define MEASURE_RELOAD_SECONDS (\d+(?:\.\d+)?)", _measure_source())
    assert seconds is not None
    assert float(seconds.group(1)) >= 6.0
    assert 'MeasureFail(client, "no_ammo_change");' in watch
    assert 'MeasureFail(client, "reload_not_done");' in watch


def test_a_reload_try_logs_the_clip_every_tenth_of_a_game_second() -> None:
    measure = _measure_source()
    period = re.search(r"#define MEASURE_CLIP_LOG_SECONDS (\d+(?:\.\d+)?)", measure)
    assert period is not None
    assert float(period.group(1)) == 0.1
    log = _function_body(measure, "void MeasureLogClip(int client, int weapon, float seconds)")
    assert "mapgen_puppet measure_clip uid=%d weapon=%s seconds=%.3f clip=%d reserve=%d in_reload=%d" in log
    assert "InReload(weapon)" in log
    watch = _reload_watch()
    assert "g_measureClipLogAt = now;" in watch[: watch.index("}")]
    due = watch.index("if (now >= g_measureClipLogAt)")
    assert (
        due
        < watch.index("MeasureLogClip(client, weapon, elapsed);")
        < watch.index("g_measureClipLogAt = now + MEASURE_CLIP_LOG_SECONDS;")
    )
    readme = (SOURCEMOD / "README.md").read_text()
    assert "`mapgen_puppet measure_clip uid=U weapon=W seconds=T clip=C reserve=R in_reload=L`" in readme


def test_each_weapon_gets_a_tactical_and_an_empty_reload_try_and_the_reload_line_names_them() -> None:
    measure = _measure_source()
    begin = _function_body(measure, "void MeasureBegin(int client)")
    # Every reload kind from tactical to interrupt gets its tries; empty lies between them.
    kinds_loop = "for (int reload = MEASURE_RELOAD_TACTICAL; reload <= MEASURE_RELOAD_INTERRUPT; reload++)"
    assert begin.index(kinds_loop) < begin.index("MeasureAdd(MEASURE_RELOAD, station, 0, reload, weapons[w]);")
    kinds = re.search(r"MEASURE_RELOAD_KINDS(?:\[\])+\s*=\s*\{([^}]*)\}", measure)
    assert kinds is not None
    assert re.findall(r'"(\w+)"', kinds.group(1)) == ["tactical", "empty", "interrupt"]
    assert "#define MEASURE_RELOAD_TACTICAL 0" in measure
    assert "#define MEASURE_RELOAD_EMPTY 1" in measure
    watch = _reload_watch()
    assert (
        "MEASURE_RELOAD_KINDS[g_tryVariant[t]], seconds, clip, full, g_measureFirstRound, last, seconds, ended);"
        in watch
    )
    protocol = (ROOT / "docs" / "dev" / "puppet-protocol.md").read_text()
    assert (
        "`mapgen_puppet measure reload map=M uid=U weapon=W kind=K seconds=S clip_after=C full=P first=F last=L"
        " end=E ended=D`" in protocol
    )
    readme = (SOURCEMOD / "README.md").read_text()
    assert "`not_dry`" in readme
    assert "`not_empty`" in readme


def test_an_empty_try_taps_attack_until_the_game_emptied_the_clip_before_it_reloads() -> None:
    run = _function_body(_measure_source(), _MEASURE_RUN)
    act = run[run.index("int weapon = EntRefToEntIndex(g_measureWeapon);", run.index("float elapsed")) :]
    fired = act.index('"mapgen_puppet measure fire map=%s uid=%d weapon=%s magazine=%d cycle=%.4f mode=%s shots=%d"')
    assert "g_measureStep = g_tryVariant[t] == MEASURE_RELOAD_TACTICAL ? 2 : 4;" in act[fired : fired + 400]
    dry = act[act.index("else if (g_measureStep == 4)") : act.index("else if (g_measureStep == 2 && WeaponReady")]
    order = [
        "if (clip == 0)",
        "g_measureStep = 2;",
        "else if (elapsed >= MEASURE_DRY_SECONDS)",
        'MeasureFail(client, "not_dry");',
        "else if (!g_measureTriggerDown && WeaponReady(weapon) && !InReload(weapon))",
        "buttons |= INS_ATTACK1;",
        "g_measureTriggerDown = true;",
        "g_measureTriggerDown = false;",
    ]
    assert [dry.index(step) for step in order] == sorted(dry.index(step) for step in order)
    assert "INS_RELOAD" not in dry


def test_each_weapon_runs_its_tactical_then_empty_then_interrupt_tries_one_step_each() -> None:
    measure = _measure_source()
    assert "#define MEASURE_RELOAD_INTERRUPT 2" in measure
    begin = _function_body(measure, "void MeasureBegin(int client)")
    weapon_loop = begin[begin.index("for (int w = 0; w < count; w++)") :]
    # The reload kinds are the outer loop, so the tries of one kind (one step) run one after another.
    kinds = weapon_loop.index(
        "for (int reload = MEASURE_RELOAD_TACTICAL; reload <= MEASURE_RELOAD_INTERRUPT; reload++)"
    )
    tries = weapon_loop.index("for (int i = 0; i < MEASURE_RELOAD_TRIES; i++)", kinds)
    assert kinds < tries < weapon_loop.index("MeasureAdd(MEASURE_RELOAD, station, 0, reload, weapons[w]);", tries)
    assert weapon_loop.count("MeasureAdd(MEASURE_RELOAD,") == 1
    assert '"tactical", "empty", "interrupt"' in measure
    # No step depends on what another step saw: the interrupt tries are not chosen by the earlier
    # reload tries.
    assert "g_measureRoundWeapon" not in measure


def _step_source() -> str:
    return _function_body(_measure_source(), "void MeasureNext(int client)")


def test_the_last_try_of_each_step_logs_the_step_with_its_status_and_reason() -> None:
    measure = _measure_source()
    assert (
        'char MEASURE_STEP_NAMES[][] = {"jump", "mantle", "reload_tactical", "reload_empty", "reload_interrupt",'
        ' "wall", "slide", "rack", "rack_kit", "grenade", "grenade_cancel", "grenade_death", "door", "door_shot",'
        ' "breakable", "pickup", "pickup_load", "drop_life", "drop_limit", "damage",'
        ' "ladder", "ladder_exit", "crouch", "crouch_gap", "lean", "hitgroup",'
        ' "magazine_sequence", "flash", "light", "cache", "suppression", "stance", "pickup_aim",'
        ' "reload_fire", "reload_throw", "sprint_throw", "sprint_reload", "sprint_release_throw",'
        ' "underbarrel_reload", "launcher_fire", "kit_change_at",'
        ' "drop_settle", "grenade_bounce", "ammo_dry", "ammo_hold", "ammo_spares", "ammo_pickup",'
        ' "hit_slow", "spawn_protection", "bot_damage", "stock_fire", "movement", "bot_fire"};' in measure
    )
    of = _function_body(measure, "int MeasureStepOf(int kind, int input)")
    assert "return MEASURE_STEP_RELOAD + input;" in of
    same = _function_body(measure, "bool MeasureSameStep(int a, int b)")
    assert "StrEqual(g_tryWeapon[a], g_tryWeapon[b])" in same
    end = _function_body(measure, "void MeasureEndStep(int client, int t)")
    assert '"mapgen_puppet measure step map=%s uid=%d name=%s weapon=%s status=%s reason=%s tries=%d failed=%d"' in end
    order = ["if (g_stepSkip)", '"skipped"', "else if (g_stepFailed > 0)", '"failed"']
    assert [end.index(step) for step in order] == sorted(end.index(step) for step in order)
    assert "MeasureClearStep();" in end
    step = _step_source()
    # The step ends when the next try belongs to another step or there is none.
    assert "if (next >= g_measureTries || !MeasureSameStep(t, next))" in step
    assert step.index("g_stepTries++;") < step.index("MeasureEndStep(client, t);") < step.index("g_measureTry = next;")
    fail = _function_body(measure, "void MeasureFail(int client, const char[] reason)")
    # A failed try counts against its step and the step goes on with its next try.
    assert fail.index("g_stepFailed++;") < fail.index("strcopy(g_stepReason") < fail.index("MeasureNext(client);")
    assert "MeasureClearStep();" in _function_body(measure, "void MeasureBegin(int client)")
    protocol = (ROOT / "docs" / "dev" / "puppet-protocol.md").read_text()
    assert "`mapgen_puppet measure step map=M uid=U name=N weapon=W status=S reason=R tries=T failed=F`" in protocol


def test_an_interrupt_try_of_a_magazine_weapon_skips_only_its_own_step() -> None:
    measure = _measure_source()
    skip = _function_body(measure, "void MeasureSkipStep(int client, const char[] reason)")
    assert '"mapgen_puppet measure_skip uid=%d weapon=%s kind=%s reason=%s"' in skip
    assert skip.index("g_stepSkip = true;") < skip.index("MeasureNext(client);")
    step = _step_source()
    # Only the tries of the same step are dropped.
    assert "while (g_stepSkip && next < g_measureTries && MeasureSameStep(t, next))" in step
    watch = _reload_watch()
    assert 'MeasureSkipStep(client, "not_round_by_round");' in watch
    assert 'MeasureFail(client, "not_round_by_round");' not in watch


def test_the_steps_convar_chooses_the_steps_a_run_takes() -> None:
    measure = _measure_source()
    assert 'g_measureSteps = CreateConVar("mapgen_puppet_measure_steps", ""' in measure
    chosen = _function_body(measure, "bool MeasureStepChosen(int step)")
    # An empty list runs every step.
    assert chosen.index("if (list[0] == '\\0')") < chosen.index("return true;")
    assert "StrEqual(names[i], MEASURE_STEP_NAMES[step])" in chosen
    add = _function_body(
        measure, "void MeasureAdd(int kind, const float station[3], int height, int input, const char[] weapon)"
    )
    assert "!MeasureStepChosen(MeasureStepOf(kind, input))" in add[: add.index("return;")]
    readme = (SOURCEMOD / "README.md").read_text()
    assert "`mapgen_puppet_measure_steps`" in readme


def test_an_interrupt_try_holds_fire_after_the_second_round_and_logs_the_shot() -> None:
    watch = _reload_watch()
    assert "g_measureFireAt = -1.0;" in watch[: watch.index("}")]
    assert "g_measureFiredAt = -1.0;" in watch[: watch.index("}")]
    # The shot is the puppet's fire event or a drop of the clip: a pump weapon whose trigger stays
    # down fires without its clip dropping.
    shot = watch.index("if (interrupt && g_measureFireAt >= 0.0 && (g_measureFiredAt >= 0.0 || dropped))")
    line = watch.index(
        '"mapgen_puppet measure interrupt map=%s uid=%d weapon=%s loaded=%d stopped=%d seconds=%.3f"', shot
    )
    # The shot is taken before the drop of the clip counts as the lowest clip of a reload.
    assert shot < line < watch.index("if (dropped)")
    assert "float shotAt = g_measureFiredAt >= 0.0 ? g_measureFiredAt : now;" in watch[shot:line]
    assert "loaded < g_measureMagazine, shotAt - g_measureFireAt);" in watch[line:]
    assert watch.index("MeasureLogAmmo(client);", shot) < line < watch.index("MeasureNext(client);", line)
    hold = watch[watch.index("if (interrupt)\n") :]
    order = [
        "if (g_measureFireAt < 0.0 && g_measureRises >= 2)",
        "g_measureFireAt = now;",
        "buttons |= INS_ATTACK1;",
        'MeasureFail(client, "no_interrupt_shot");',
        'MeasureSkipStep(client, "not_round_by_round");',
        'MeasureFail(client, "no_second_round");',
        "return Plugin_Changed;",
        "if (ended ||",
    ]
    assert [hold.index(step) for step in order] == sorted(hold.index(step) for step in order)
    # An interrupt try gives no reload line: its reload is cut short.
    assert hold.index("return Plugin_Changed;") < hold.index(RELOAD_LINE)
    protocol = (ROOT / "docs" / "dev" / "puppet-protocol.md").read_text()
    assert "`mapgen_puppet measure interrupt map=M uid=U weapon=W loaded=N stopped=P seconds=S`" in protocol
    readme = (SOURCEMOD / "README.md").read_text()
    assert "`mapgen_puppet measure_skip uid=U weapon=W kind=interrupt reason=not_round_by_round`" in readme
    for reason in ("`no_second_round`", "`not_round_by_round`", "`no_interrupt_shot`"):
        assert reason in readme


def test_the_puppet_s_fire_event_after_the_interrupt_press_marks_the_interrupt_shot() -> None:
    puppet = puppet_source()
    assert 'HookEvent("weapon_fire", Event_WeaponFire, EventHookMode_Post);' in puppet
    handler = _function_body(puppet, "public void Event_WeaponFire(Event event, const char[] name, bool dontBroadcast)")
    assert 'MeasureWeaponFire(GetClientOfUserId(event.GetInt("userid")));' in handler
    fire = _function_body(_measure_source(), "void MeasureWeaponFire(int client)")
    # Only the measuring puppet's first shot after the press of fire counts.
    for check in ("client == g_measureClient", "g_measureFireAt >= 0.0", "g_measureFiredAt < 0.0"):
        assert check in fire
    assert "g_measureFiredAt = GetGameTime();" in fire


def test_the_reload_line_times_the_first_round_the_last_round_and_the_end() -> None:
    watch = _reload_watch()
    # The last round is counted from the press, like the first.
    assert "float last = g_measureRoundAt - g_measureSince;" in watch
    end = watch.index("if (ended ||")
    assert watch.index("float last", end) < watch.index(RELOAD_LINE, end)
    readme = (SOURCEMOD / "README.md").read_text()
    assert "to the first round (`first`), to the last round (`last`) and to the end of the reload (`end`" in readme


def test_the_rack_tries_resupply_and_buy_their_kit_with_the_commands_a_player_sends() -> None:
    measure = _measure_source()
    rack = _function_body(
        measure, "void MeasureRackAct(int client, int &buttons, float now, const char[] map, int uid)"
    )
    kit = _function_body(measure, "void MeasureKitAct(int client, float now, const char[] map, int uid)")
    # The game's own refill is not how a player resupplies; the command works only in a resupply zone.
    assert "g_resupply" not in rack
    assert "g_resupply" not in kit
    assert 'FakeClientCommand(client, "inventory_resupply");' in _function_body(
        measure, "void MeasureResupply(int client)"
    )
    assert "MeasureResupply(client);" in rack
    assert "MeasureResupply(client);" in kit
    assert 'FakeClientCommand(client, "inventory_buy_weapon %d -1 0 -1", id);' in measure
    assert '"no_resupply_zone"' in rack
    assert '"not_in_kit"' in rack
    # The spawn kit try respawns and times from the respawn.
    assert "ForceRespawnPuppet(client)" in kit
    # A pickup drops the weapon only after the shot that used it.
    assert rack.index("SDKHooks_DropWeapon") > rack.index("if (g_measureStep == 4)")
    fail = _function_body(measure, "void MeasureFail(int client, const char[] reason)")
    assert '" source=%s variant=%s"' in fail
    assert '" source=%s"' in fail


def test_a_resupply_that_does_not_refill_fails_with_its_own_reason() -> None:
    measure = _measure_source()
    rack = _function_body(
        measure, "void MeasureRackAct(int client, int &buttons, float now, const char[] map, int uid)"
    )
    kit = _function_body(measure, "void MeasureKitAct(int client, float now, const char[] map, int uid)")
    for body in (rack, kit):
        # no_resupply_zone only when the map has no zone; a resupply in the zone that gave nothing is no_refill.
        assert body.count('"no_resupply_zone"') == 1
        assert body.index('"no_resupply_zone"') > body.index("if (!g_zoneFound)")
        assert '"no_refill"' in body
    # With no firearm after the first resupply, a buy that spent no supply was refused, not unrefilled.
    assert 'MeasureFail(client, g_measureBuySpent ? "no_refill" : "buy_refused");' in rack
    assert rack.index('"not_in_kit"') < rack.index('"buy_refused"')
    protocol = (ROOT / "docs" / "dev" / "puppet-protocol.md").read_text()
    assert "`no_refill`" in protocol


def test_the_measurement_turns_off_the_resupply_delay() -> None:
    measure = _measure_source()
    delay = _function_body(measure, "void MeasureNoResupplyDelay()")
    assert "cvar.SetInt(0);" in delay
    for name in ("mp_player_resupply_coop_delay_base", "mp_player_resupply_coop_delay_max"):
        assert f'"{name}"' in measure
    assert "MeasureNoResupplyDelay();" in measure


def test_the_kit_tries_buy_back_the_class_firearms_and_log_their_slots() -> None:
    measure = _measure_source()
    buy = _function_body(measure, "void MeasureBuyKit(int client)")
    sell = buy.index("MeasureSellKit(client);")
    # The class's firearms are read before the sale and bought after the listed weapons.
    assert buy.index("MeasureListKit(client)") < sell
    assert buy.index("MeasureBuy(client, weapons[w]);") < buy.index("MeasureBuy(client, held[k]);")
    assert sell < buy.index("MeasureBuy(client, weapons[w]);")
    # The class kit may hold no secondary, so the kit tries each pistol of the theater as well.
    assert sell < buy.index("MeasureBuy(client, MEASURE_SECONDARIES[k]);")
    for pistol in ("weapon_m9", "weapon_m45", "weapon_m1911", "weapon_makarov", "weapon_model10"):
        assert f'"{pistol}"' in measure.split("char MEASURE_SECONDARIES[][] = ", 1)[1].split(";", 1)[0]
    kit = _function_body(measure, "void MeasureKitAct(int client, float now, const char[] map, int uid)")
    assert kit.count("MeasureLogKit(client);") == 2
    assert "GetPlayerWeaponSlot(client, slot)" in _function_body(
        measure, "int MeasureWeaponSlot(int client, int weapon)"
    )


def test_a_buy_logs_the_supply_around_it_and_the_puppet_has_supply_to_buy() -> None:
    measure = _measure_source()
    buy = _function_body(measure, "int MeasureBuy(int client, const char[] classname)")
    command = buy.index('FakeClientCommand(client, "inventory_buy_weapon %d -1 0 -1", id);')
    reads = [i for i in range(len(buy)) if buy.startswith('GetEntProp(client, Prop_Send, "m_nAvailableTokens")', i)]
    assert len(reads) == 2
    assert reads[0] < command < reads[1]
    assert "g_measureBuySpent = after < before;" in buy
    assert '"mapgen_puppet measure_buy uid=%d weapon=%s id=%d available_before=%d available_after=%d"' in buy
    assert "#define MEASURE_SUPPLY_TOKENS 120" in measure
    assert "MeasureSupplySettings();" in measure


def test_the_puppet_gets_the_supply_that_the_buy_reads_after_selling_its_kit() -> None:
    measure = _measure_source()
    sell_kit = _function_body(measure, "void MeasureSellKit(int client)")
    sale = sell_kit.index('FakeClientCommand(client, "inventory_sell_all");')
    # The buy compares the cost with the available tokens, and the sale refunds into them, so they are
    # raised after the sale; the received tokens count only at a spawn.
    available = sell_kit.index('SetEntProp(client, Prop_Send, "m_nAvailableTokens", MEASURE_SUPPLY_TOKENS);')
    received = sell_kit.index('SetEntProp(client, Prop_Send, "m_nRecievedTokens", MEASURE_SUPPLY_TOKENS);')
    assert received < sale < available
    rack = _function_body(
        measure, "void MeasureRackAct(int client, int &buttons, float now, const char[] map, int uid)"
    )
    kit_buy = _function_body(measure, "void MeasureBuyKit(int client)")
    for body in (rack, kit_buy):
        assert '"inventory_sell_all"' not in body
        assert body.index("MeasureSellKit(client);") < body.index("MeasureBuy(client, ")


def test_a_resupply_that_gives_a_new_weapon_counts_as_a_refill() -> None:
    rack = _function_body(
        _measure_source(), "void MeasureRackAct(int client, int &buttons, float now, const char[] map, int uid)"
    )
    assert "if (refilled == -1 || (refilled == weapon && MeasureClip(refilled) < MeasureMaxClip(refilled)))" in rack
    assert '"mapgen_puppet measure_refill uid=%d weapon=%s before=%d after=%d clip=%d max_clip=%d"' in rack


def test_the_bullet_reach_check_traces_the_barrel_with_the_aim_error_taken_out() -> None:
    # The drawn aim error makes the bullets miss on purpose; the check that a wall or a prop does not
    # stop the shot must not also refuse every shot that the error puts beside the target.
    source = puppet_source()
    check = _function_body(source, "void CheckLineOfFire(")
    assert "muzzleHit != other" not in check
    assert "AimedShotHit(" in check
    path = _function_body(source, "void AimedBulletPath(")
    # Source pitch grows downward and the error's pitch upward, as SteerBarrel adds them.
    assert "angles[0] = WrapAngle(angles[0] + errorPitch);" in path
    assert "angles[1] = WrapAngle(angles[1] - errorYaw);" in path


def _rack_body() -> str:
    return _function_body(
        _measure_source(), "void MeasureRackAct(int client, int &buttons, float now, const char[] map, int uid)"
    )


def test_a_rack_resupply_try_of_a_weapon_that_no_class_can_carry_fails_not_in_kit_without_buying() -> None:
    rack = _rack_body()
    lookup = rack.index("if (!MeasureWeaponClass(g_tryWeapon[t], squad, slot))")
    refusal = rack.index('MeasureFail(client, "not_in_kit");', lookup)
    # The class table is read before the sale and the buy, and a weapon it does not list fails at once.
    assert lookup < refusal < rack.index("MeasureSellKit(client);") < rack.index("MeasureBuy(client, ")
    assert rack[refusal:].index("return;") < rack[refusal:].index("MeasureSellKit(client);")
    # Without a class table the puppet keeps its class and buys as before.
    assert rack.index("if (classes[0] != '\\0')") < lookup
    measure = _measure_source()
    parse = _function_body(measure, "bool MeasureWeaponClass(const char[] weapon, int &squad, int &slot)")
    assert "g_measureClasses.GetString(list, sizeof(list));" in parse
    assert 'ExplodeString(parts[1], ":", place, 2, sizeof(place[])) == 2' in parse
    assert 'CreateConVar("mapgen_puppet_measure_classes", ""' in measure


def test_a_rack_resupply_try_settles_at_its_station_after_the_class_respawn_before_it_buys() -> None:
    rack = _rack_body()
    wait = rack[rack.index("if (g_measureStep == 20 || g_measureStep == 21)") :]
    wait = wait[: wait.index("int weapon = EntRefToEntIndex(g_measureWeapon);")]
    alive = wait.index("else if (g_measureStep == 21 && IsPlayerAlive(client))")
    # A respawned puppet is not yet in the resupply zone: it goes back through the teleport and the
    # settle every try starts with, and buys only once it stands still at the station.
    assert alive < wait.index("g_measureState = MEASURE_TELEPORT;")
    assert "g_measureStep = 0;" not in wait[alive:]
    settle = _measure_source()
    settle = settle[settle.index("if (g_measureState == MEASURE_SETTLE)") :]
    ready = settle.index("bool ready = onGround && !ducking && now - g_measureSince >= MEASURE_SETTLE_SECONDS;")
    assert ready < settle.index("g_measureStep = 0;") < settle.index("g_measureState = MEASURE_ACT;")


def test_a_rack_resupply_try_takes_the_class_of_its_weapon_before_it_buys() -> None:
    rack = _rack_body()
    join = rack.index("MeasureJoinClass(client, squad, slot, now);")
    assert rack.index("NetpropSquad(client, heldSquad, heldSlot);") < join < rack.index("MeasureSellKit(client);")
    assert "g_measureStep = 20;" in rack[join:]
    # The new class gives its kit at a spawn: confirm the kit and respawn once the game confirms the slot,
    # then go back to the station and buy again.
    wait = rack[rack.index("if (g_measureStep == 20 || g_measureStep == 21)") :]
    confirmed = wait.index("if (g_measureStep == 20 && SlotConfirmed(client))")
    assert (
        confirmed
        < wait.index('FakeClientCommand(client, "inventory_confirm");')
        < wait.index("ForceRespawnPuppet(client)")
    )
    assert "else if (g_measureStep == 21 && IsPlayerAlive(client))" in wait
    assert '"class_change"' in wait
    # A second class change in the same try fails instead of looping.
    assert "g_rackClassTry == t" in rack
    seating = (SOURCEMOD / "mapgen_seating.inc").read_text()
    assert 'FakeClientCommand(client, "joinsquad %d %d", squad, slot);' in _function_body(
        seating, "void JoinSlot(int client, int squad, int slot)"
    )
