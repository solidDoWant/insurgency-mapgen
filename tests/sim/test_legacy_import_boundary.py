"""AST import boundary guard preventing new dependencies on legacy duplicated simulator modules."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Final

SRC_ROOT: Final = Path(__file__).resolve().parents[2] / "src" / "mapgen"
CORE_ROOT: Final = SRC_ROOT / "sim" / "core"

LEGACY_SIM_MODULES: Final[frozenset[str]] = frozenset(
    {
        "jaxbatch",
        "level0env",
        "level1env",
        "level2env",
        "level0hook",
        "jaxstock",
        "jaxmotor",
        "jaxexplosives",
        "level1loop",
        # The private parts of the modules above, where most of their rules are.
        "_jaxbatch_engagement",
        "_jaxbatch_policies",
        "_jaxbatch_runtime",
        "_jaxbatch_sight",
        "_jaxbatch_together",
        "_jaxexplosives_blast",
        "_jaxexplosives_tables",
        "_jaxstock_aim",
        "_jaxstock_combat",
        "_jaxstock_tables",
        "_level0env_fields",
        "_level0env_observe",
        "_level0env_step",
        "_level0env_types",
        "_level0hook_helpers",
        "_level0hook_motion",
        "_level1env_orders",
        "_level1env_senses",
        "_level1env_types",
        "_level2env_helpers",
    }
)

# Frozen allowlist of pre-existing modules under src/mapgen/ that still import legacy simulator code.
# Entries may only be removed as modules migrate onto mapgen.sim.core; never add new modules here.
# The private parts of the legacy modules that import each other are listed too.
LEGACY_ALLOWLIST: Final[frozenset[str]] = frozenset(
    {
        "sim/_calibrate_report.py",
        "sim/_jaxbatch_engagement.py",
        "sim/_jaxbatch_policies.py",
        "sim/_jaxbatch_runtime.py",
        "sim/_jaxbatch_sight.py",
        "sim/_jaxbatch_together.py",
        "sim/_jaxexplosives_blast.py",
        "sim/_jaxexplosives_tables.py",
        "sim/_jaxstock_aim.py",
        "sim/_jaxstock_combat.py",  # a private part that imports only other parts
        "sim/_jaxstock_tables.py",
        "sim/_level0env_fields.py",
        "sim/_level0env_observe.py",
        "sim/_level0env_step.py",
        "sim/_level0env_types.py",
        "sim/_level0hook_helpers.py",
        "sim/_level0hook_motion.py",
        "sim/_level1env_orders.py",
        "sim/_level1env_senses.py",
        "sim/_level1env_types.py",
        "sim/_level2env_helpers.py",
        "sim/_trainer_config.py",
        "sim/_trainer_net.py",
        "sim/aimexam.py",
        "sim/aimstage.py",
        "sim/bench.py",
        "sim/calibrate.py",
        "sim/chargeuse.py",
        "sim/compare.py",
        "sim/curriculum_trainer.py",
        "sim/explosive_use.py",
        "sim/fingerprint.py",
        "sim/grenadeconflicts.py",
        "sim/grenadeenv.py",
        "sim/grenadeexam.py",
        "sim/grenadestage.py",
        "sim/inferbench.py",
        "sim/inferlearned.py",
        "sim/jaxbatch.py",
        "sim/jaxbullets.py",
        "sim/jaxexplosives.py",
        "sim/jaxkits.py",
        "sim/jaxlayered.py",
        "sim/jaxplay.py",
        "sim/jaxprotection.py",
        "sim/jaxrestricted.py",
        "sim/jaxresupply.py",
        "sim/jaxscripted.py",
        "sim/jaxsightmemory.py",
        "sim/jaxstock.py",
        "sim/learnability.py",
        "sim/level0env.py",
        "sim/level0exam.py",
        "sim/level0hook.py",
        "sim/level0loadout.py",
        "sim/level0orderinput.py",
        "sim/level0recoil.py",
        "sim/level0reference.py",
        "sim/level0skills.py",
        "sim/level0tables.py",
        "sim/level1blast.py",
        "sim/level1cache.py",
        "sim/level1cacheexam.py",
        "sim/level1chargeexam.py",
        "sim/level1env.py",
        "sim/level1exam.py",
        "sim/level1fights.py",
        "sim/level1film.py",
        "sim/level1games.py",
        "sim/level1guns.py",
        "sim/level1handover.py",
        "sim/level1heads.py",
        "sim/level1hearing.py",
        "sim/level1league.py",
        "sim/level1learn.py",
        "sim/level1learned.py",
        "sim/level1loop.py",
        "sim/level1observe.py",
        "sim/level1own.py",
        "sim/level1pickup.py",
        "sim/level1pin.py",
        "sim/level1places.py",
        "sim/level1players.py",
        "sim/level1policy.py",
        "sim/level1progress.py",
        "sim/level1rollouts.py",
        "sim/level1route.py",
        "sim/level1run.py",
        "sim/level1setupvalue.py",
        "sim/level1supply.py",
        "sim/level1team.py",
        "sim/level1trainer.py",
        "sim/level1utility.py",
        "sim/level2commanders.py",
        "sim/level2env.py",
        "sim/level2exam.py",
        "sim/level2held.py",
        "sim/level2kits.py",
        "sim/level2lower.py",
        "sim/level2memory.py",
        "sim/level2orders.py",
        "sim/level2pin.py",
        "sim/level2policy.py",
        "sim/level2reports.py",
        "sim/level2stage.py",
        "sim/movementexam.py",
        "sim/movementstage.py",
        "sim/observation_sources.py",
        "sim/orderbridge.py",
        "sim/perceptionsettings.py",
        "sim/perfbench.py",
        "sim/pickupexam.py",
        "sim/play.py",
        "sim/positionalexam.py",
        "sim/positionalstage.py",
        "sim/recorded.py",
        "sim/rehearsal.py",
        "sim/resim.py",
        "sim/sanity.py",
        "sim/screen.py",
        "sim/shootexam.py",
        "sim/shootstage.py",
        "sim/sidebyside.py",
        "sim/skillexam.py",
        "sim/skillstage.py",
        "sim/supply.py",
        "sim/trainer.py",
        "sim/trainprofile.py",
        "sim/utilityorder.py",
    }
)

# Load-time imports through which a module outside LEGACY_ALLOWLIST still loads legacy code, as "importer > imported"
# (without "mapgen."), by reason. Entries may only be removed; never add new ones.
LOAD_ALLOWLIST: Final[dict[str, tuple[str, ...]]] = {
    "The live scripted puppets play the old policy classes, which need their own file first.": (
        "build.brain > sim.jaxlayered",
        "build.brain > sim.jaxscripted",
    ),
    "Config and report names that stay still live in old trainer modules.": (
        "build.puppet_throw > sim.grenadeenv",
        "report.site > sim.curriculum_trainer",
        "sim.cacheattack > sim.grenadeenv",
        "sim.grenadetable > sim.grenadeenv",
    ),
    "The split constants and the input loader still live in calibrate, next to the old fit.": (
        "cli > sim.calibrate",
        "sim.calibrate_timing > sim.calibrate",
        "sim.confirm > sim.calibrate",
        "sim.stage_compare > sim.calibrate",
        "sim.stage_compare > sim.compare",
    ),
    "Screen, evolve, confirm and play run a full old match, and core has none yet.": (
        "cli > sim.play",
        "cli > sim.screen",
        "generate.gate > sim.screen",
        "generate.loop > sim.screen",
        "sim.confirm > sim.jaxlayered",
        "sim.confirm > sim.jaxplay",
        "sim.evolve > sim.jaxlayered",
        "sim.evolve > sim.jaxplay",
        "sim.exploit > sim.jaxlayered",
        "sim.exploit > sim.jaxplay",
    ),
    "Runners of the old trainers and exams, which are removed with them.": (
        "sim.curriculum_run > sim.aimstage",
        "sim.curriculum_run > sim.curriculum_trainer",
        "sim.curriculum_run > sim.grenadestage",
        "sim.curriculum_run > sim.level2pin",
        "sim.curriculum_run > sim.level2stage",
        "sim.curriculum_run > sim.movementstage",
        "sim.curriculum_run > sim.positionalstage",
        "sim.curriculum_run > sim.shootstage",
        "sim.curriculum_run > sim.skillstage",
        "sim.curriculum_run > sim.trainer",
        "sim.level2load > sim.level1learned",
        "sim.level2load > sim.level1pin",
        "sim.level2load > sim.level1run",
        "sim.level2load > sim.level1trainer",
        "sim.level2load > sim.level2lower",
        "sim.level2load > sim.level2pin",
        "sim.level2load > sim.trainer",
        "sim.netlatency > sim.trainer",
        "sim.overfit > sim.movementexam",
        "sim.sweep > sim.curriculum_trainer",
        "sim.sweep > sim.trainer",
        "sim.sweep_driver > sim.curriculum_trainer",
        "sim.sweep_driver > sim.trainer",
    ),
    "Tables and helpers of the old match and its levels, which move or are removed with them.": (
        "sim.kit_device > sim.jaxbullets",
        "sim.kit_table > sim.jaxbullets",
        "sim.kit_table > sim.level0loadout",
        "sim.kitreport > sim.level0loadout",
        "sim.level0io > sim.level0orderinput",
        "sim.level0weapons > sim.level0recoil",
        "sim.level1areanet > sim.level1guns",
        "sim.level1areanet > sim.level1heads",
        "sim.level1glances > sim.level1guns",
        "sim.level1memory > sim.level0loadout",
        "sim.level1observations > sim.level1film",
        "sim.level1recall > sim.level0loadout",
        "sim.level1watch > sim.utilityorder",
        "sim.skillknobs > sim.level0loadout",
        "sim.weapon_stats > sim.level0recoil",
    ),
}


@cache
def _legacy_imports_in_file(path: Path) -> set[str]:
    """Return any legacy simulator module names imported (absolutely or relatively) by ``path``."""
    pkg_parts = ["mapgen", *path.relative_to(SRC_ROOT).parts[:-1]]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if len(parts) >= 3 and parts[0] == "mapgen" and parts[1] == "sim" and parts[2] in LEGACY_SIM_MODULES:
                    found.add(parts[2])
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                mod_parts = base + (node.module.split(".") if node.module else [])
            else:
                mod_parts = node.module.split(".") if node.module else []
            if (
                len(mod_parts) >= 3
                and mod_parts[0] == "mapgen"
                and mod_parts[1] == "sim"
                and mod_parts[2] in LEGACY_SIM_MODULES
            ):
                found.add(mod_parts[2])
            elif mod_parts == ["mapgen", "sim"]:
                for alias in node.names:
                    if alias.name in LEGACY_SIM_MODULES:
                        found.add(alias.name)
    return found


def test_no_new_module_imports_legacy_sim_modules() -> None:
    """Every module under src/mapgen/ outside LEGACY_ALLOWLIST must stay free of legacy sim imports."""
    violations: dict[str, list[str]] = {}
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel in LEGACY_ALLOWLIST:
            continue
        imported = _legacy_imports_in_file(path)
        if imported:
            violations[rel] = sorted(imported)
    assert not violations, f"New legacy simulator imports found outside LEGACY_ALLOWLIST: {violations}"


def test_sim_core_has_zero_legacy_sim_imports() -> None:
    """No module under src/mapgen/sim/core/ may import any of the legacy duplicated simulator modules."""
    assert not any(entry.startswith("sim/core/") for entry in LEGACY_ALLOWLIST)
    violations: dict[str, list[str]] = {}
    for path in sorted(CORE_ROOT.rglob("*.py")):
        imported = _legacy_imports_in_file(path)
        if imported:
            violations[path.relative_to(SRC_ROOT).as_posix()] = sorted(imported)
    assert not violations, f"Legacy simulator imports found inside src/mapgen/sim/core/: {violations}"


def _name(path: Path) -> str:
    return ".".join(["mapgen", *path.relative_to(SRC_ROOT).with_suffix("").parts]).removesuffix(".__init__")


def _load_time_imports(nodes: Iterator[ast.AST]) -> Iterator[ast.Import | ast.ImportFrom]:
    """The import statements that run when a module is imported: not those in functions or under TYPE_CHECKING."""
    for node in nodes:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test):
            yield from _load_time_imports(iter(node.orelse))
        elif isinstance(node, ast.Import | ast.ImportFrom):
            yield node
        else:
            yield from _load_time_imports(ast.iter_child_nodes(node))


@cache
def _load_graph() -> dict[str, frozenset[str]]:
    """Every module under src/mapgen/ and the modules of the package that importing it loads directly."""
    paths = {_name(path): path for path in SRC_ROOT.rglob("*.py")}
    graph: dict[str, frozenset[str]] = {}
    for name, path in paths.items():
        parts = name.split(".")
        package = parts if path.name == "__init__.py" else parts[:-1]
        targets = [name]  # loads its parent packages
        for node in _load_time_imports(iter(ast.parse(path.read_text(encoding="utf-8")).body)):
            if isinstance(node, ast.Import):
                targets += [alias.name for alias in node.names]
                continue
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join([*base, *([node.module] if node.module else [])])
            targets += [module, *(f"{module}.{alias.name}" for alias in node.names)]
        loaded: set[str] = set()
        for target in targets:
            pieces = target.split(".")
            loaded.update(".".join(pieces[:end]) for end in range(1, len(pieces) + 1))
        graph[name] = frozenset(loaded & paths.keys()) - {name}
    return graph


_LEGACY_NAMES: Final = frozenset(f"mapgen.sim.{module}" for module in LEGACY_SIM_MODULES)


def _loading_legacy() -> set[str]:
    """The legacy modules and every module that loads one of them when imported."""
    graph = _load_graph()
    found = set(_LEGACY_NAMES)
    while more := {name for name, loaded in graph.items() if name not in found and loaded & found}:
        found |= more
    return found


def test_legacy_allowlist_has_no_stale_entries() -> None:
    stale = sorted(
        rel for rel in LEGACY_ALLOWLIST if not (SRC_ROOT / rel).is_file() or not _legacy_imports_in_file(SRC_ROOT / rel)
    )
    assert not stale, f"Remove these from LEGACY_ALLOWLIST, they import no legacy module: {stale}"


def test_legacy_code_is_loaded_only_through_allowed_imports() -> None:
    """A module outside LEGACY_ALLOWLIST must not load legacy code through another module either."""
    old = _LEGACY_NAMES | {_name(SRC_ROOT / rel) for rel in LEGACY_ALLOWLIST}
    loading = _loading_legacy()
    found = {
        f"{name.removeprefix('mapgen.')} > {target.removeprefix('mapgen.')}"
        for name, loaded in _load_graph().items()
        if name not in old
        for target in loaded & old & loading
    }
    allowed = {edge for edges in LOAD_ALLOWLIST.values() for edge in edges}
    assert not found - allowed, f"New imports that load legacy simulator code: {sorted(found - allowed)}"
    assert not allowed - found, f"Remove these from LOAD_ALLOWLIST: {sorted(allowed - found)}"


def test_importing_sim_core_loads_no_legacy_module() -> None:
    graph = _load_graph()
    came_from: dict[str, str] = {name: "" for name in graph if f"{name}.".startswith("mapgen.sim.core.")}
    assert came_from
    queue = sorted(came_from)
    for name in queue:
        for target in sorted(graph[name] - came_from.keys()):
            came_from[target] = name
            queue.append(target)
    chains: list[str] = []
    for legacy in sorted(_LEGACY_NAMES & came_from.keys()):
        chain = [legacy]
        while came_from[chain[-1]]:
            chain.append(came_from[chain[-1]])
        chains.append(" > ".join(reversed(chain)))
    assert not chains, f"Importing mapgen.sim.core loads legacy simulator code: {chains}"
