"""AST import boundary guard preventing new dependencies on legacy duplicated simulator modules."""

from __future__ import annotations

import ast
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
    }
)

# Frozen allowlist of pre-existing modules under src/mapgen/ that still import legacy simulator code.
# Entries may only be removed as modules migrate onto mapgen.sim.core; never add new modules here.
LEGACY_ALLOWLIST: Final[frozenset[str]] = frozenset(
    {
        "build/brain.py",
        "sim/_calibrate_report.py",
        "sim/_jaxbatch_engagement.py",
        "sim/_jaxbatch_policies.py",
        "sim/_jaxbatch_runtime.py",
        "sim/_jaxbatch_sight.py",
        "sim/_jaxbatch_together.py",
        "sim/_jaxexplosives_blast.py",
        "sim/_jaxexplosives_tables.py",
        "sim/_jaxstock_aim.py",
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
        "sim/bipod.py",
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
        "sim/jaxskills.py",
        "sim/jaxstock.py",
        "sim/keepapart.py",
        "sim/leaning.py",
        "sim/learnability.py",
        "sim/level0env.py",
        "sim/level0exam.py",
        "sim/level0hook.py",
        "sim/level0io.py",
        "sim/level0loadout.py",
        "sim/level0order.py",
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
