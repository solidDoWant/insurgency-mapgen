"""Which tests a pull request needs. `unit`: those that import a changed file, directly or not.
Split stages: those that changed or import a changed file themselves, up to a time estimate.

Usage: python3 -m tests.ci.select_tests [BASE]
       python3 -m tests.ci.select_tests --stage STAGE [BASE]   (the files of a split stage that a pull request runs)
       python3 -m tests.ci.select_tests --plan DIR [BASE]      (every stage's files at once, one file per stage in DIR)
       python3 -m tests.ci.select_tests --empty-stages         (the split stages with no file to run: all paused)

Prints one test file per line. A change under `.tekton/images/` selects the tests in `tests/build`.
A change to the CI config (`ci.yaml`, `Makefile`, the rest of `.tekton/`, the
dependency files) selects no test by itself: `tests/ci` checks its consistency and `master` runs the
rest. A data file selects the tests whose source names it or its folder (`named_data`), and the tests that import
the Python files that sit beside it. The tests of the split stages (`sim`, `solve`, ...) are never listed here: each
split stage runs the ones that reach a change (`--stage`). The tests in tests/ci always run. No stage runs a file that
tests/paused_model_tests.txt pauses, on a pull request or on master.
"""

import fnmatch
import functools
import json
import math
import re
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path

from tests.ci import sim_groups
from tests.ci import stage_closure as sc

# These look at the repository as a whole (they list its files, read its history or collect every test), so no graph
# says what they depend on: every run runs them, and the result cache never skips them (tests/ci/result_cache.py).
ALWAYS = ("tests/ci", "tests/test_corpus_map_selection.py")
# Test files that pin a whole run's output (a digest, a checkpoint fingerprint, a level-to-level parity check). They
# reach almost every simulator file only through env construction or a fixture factory, so the import graph misses
# them. A pull request that changes a file under SIM_SOURCE_PREFIX runs each of them, whatever the graph says.
# A paused file (tests/paused_model_tests.txt) is left out like any other until it is unpaused.
SIM_PINNED_TESTS = (
    "tests/sim/test_core_physics_p0_parity.py",
    "tests/sim/test_drops_off_digest.py",
    "tests/sim/test_fingerprint.py",
    "tests/sim/test_fingerprint_file.py",
    "tests/sim/test_hull_players.py",
    "tests/sim/test_jax_cache.py",
    "tests/sim/test_level0io.py",
    "tests/sim/test_level1_pickup_head.py",
    "tests/sim/test_level2_contract_orders.py",
    "tests/sim/test_level2stage.py",
    "tests/sim/test_level_contract.py",
    "tests/sim/test_loadout_engagement.py",
    "tests/sim/test_movement_target_obstacle.py",
    "tests/sim/test_observed_loadout.py",
    "tests/sim/test_play_loop.py",
    "tests/sim/test_positional_routes.py",
    "tests/sim/test_trace_package.py",
    # Every file of the parity guard, so a new one needs no entry here.
    *sorted(p.relative_to(sc.ROOT).as_posix() for p in (sc.ROOT / "tests/sim").glob("test_parity_*.py")),
)
SIM_SOURCE_PREFIX = "src/mapgen/sim/"
# Each worker imports JAX and holds a few hundred MiB; four fit the 4 GiB pull request pod beside the other stages.
MAX_WORKERS = 4
# Mirrors `not-code` in ci.yaml.
NOT_CODE = ("*.md", "docs/**", ".claude/**", "LICENSE", ".github/renovate.json5", ".github/renovate/**")
# Changes to these alter how CI runs, not what a test imports; `master` validates them.
CONFIG_FILES = set(sc.ENVIRONMENT_FILES)


@functools.cache
def _markdown_in(root: Path) -> list[str]:
    out = subprocess.run(["git", "ls-files", "*.md"], cwd=root, check=True, capture_output=True, text=True).stdout
    return out.splitlines()


def _tracked_markdown() -> list[str]:
    return _markdown_in(sc.ROOT)


def names_data_file(text: str, file: str) -> bool:
    """Whether a source text names a data file by its file name.

    Several Markdown pages share a name (every folder has a README.md), so for those the folder name
    must appear quoted too: `SOURCEMOD / "README.md"` names the page in `sourcemod/`, not every README.md.
    """
    path = Path(file)
    if path.name not in text:
        return False
    if path.suffix != ".md" or ("/" in file and file in text):
        return True
    if not any(o != file and Path(o).name == path.name for o in _tracked_markdown()):
        return True
    folder = path.parent.name
    return bool(folder) and bool(re.search(rf"[\"']{re.escape(folder)}[\"']", text, re.IGNORECASE))


# Folders whose name stands in most tests; a test that names one does not read every file somewhere under it.
WIDE_FOLDERS = ("tests/fixtures", "src/mapgen")


@functools.cache
def _folders_of(file: str) -> tuple[Path, ...]:
    """The folders that stand for a data file when a test names them: its own, and the ones above it from the second
    level down (a test that names `deploy/chart` can run a program that reads all of it)."""
    own = Path(file).parent
    above = [p for p in own.parents if len(p.parts) > 1 and p.as_posix() not in WIDE_FOLDERS]
    return (own, *above) if own.parts else ()


_PATTERN = re.compile(r"[\w.\[\]-]*\*[\w.*\[\]-]*")


def _in_named_folders(source: str, files: tuple[str, ...]) -> set[str]:
    """The files in a folder that a test's strings name, by its name alone (`ROOT / "sourcemod"`) or by its path, and
    the files under a named folder, at any depth, whose name a pattern among the strings matches (`"fixtures"` and
    `"**/*.nav"`). Such a test never shows the name of a file."""
    strings = sc.strings(sc.ROOT / source)
    names = sc.folder_names(sc.ROOT / source)
    paths = "\n".join(text for text in strings if "/" in text)
    last = {text.rpartition("/")[2] for text in strings if "*" in text}
    patterns = [p for p in last if _PATTERN.fullmatch(p) and re.search(r"\w", p)]

    @functools.cache
    def named(folder: Path) -> bool:
        path = folder.as_posix()
        # The path must end there: `deploy/chart/values.yaml` names one file, not the folder.
        end = r"/?(?![\w/.-])"
        ends = (path, *(folder.relative_to(p).as_posix() for p in folder.parents if p.parts))
        return not names.isdisjoint(ends) or (
            "/" in path and path in paths and re.search(rf"(?<![\w.-]){re.escape(path)}{end}", paths) is not None
        )

    def matched(file: str) -> bool:
        name = Path(file).name
        return any(fnmatch.fnmatch(name, p) for p in patterns) and any(map(named, Path(file).parents))

    return {file for file in files if any(map(named, _folders_of(file))) or matched(file)}


@functools.cache
def _data_files_in(checkout: Path) -> tuple[str, ...]:
    out = subprocess.run(["git", "ls-files"], cwd=checkout, check=True, capture_output=True, text=True).stdout
    return tuple(f for f in sorted(out.splitlines()) if not f.endswith(".py") and (checkout / f).is_file())


def _fixture_folder(file: str) -> str:
    """The name of the fixture (`tests/fixtures/<name>/...`) that a file belongs to, or an empty string."""
    parts = Path(file).parts
    return parts[2] if parts[:2] == ("tests", "fixtures") and len(parts) > 3 else ""


def named_data(source: str) -> frozenset[str]:
    """The data files (every tracked file that is not Python) that a Python file names: by the file's name, by its
    fixture folder, or, for a file under tests/, by a folder or a pattern. And the files that belong to those
    (`_named_beside`): the base of a page template, the includes of a plugin, the `.stages` file of a log.

    Only strings count. A comment or a docstring that points to a page opens nothing, and would put the page into the
    cache key of every test that imports the module.
    """
    stat = (sc.ROOT / source).stat()
    return _named_data_in(sc.ROOT, source, stat.st_mtime_ns, stat.st_size)


@functools.cache
def _named_data_in(checkout: Path, source: str, mtime_ns: int, size: int) -> frozenset[str]:
    found = _named_directly(source, tuple(f for f in _data_files_in(checkout) if f != "uv.lock"))
    for data in tuple(found):
        found |= _named_beside(checkout, data)
    return frozenset(found)


def _named_directly(source: str, files: tuple[str, ...]) -> set[str]:
    text = "\n".join(f'"{value}"' for value in sc.strings(sc.ROOT / source))
    found = {f for f in files if names_data_file(text, f)}
    found |= {f for f in files if (holder := _fixture_folder(f)) and f'"{holder}"' in text}
    if source.startswith("tests/"):
        found |= _in_named_folders(source, files)
    return found


def _sources_naming(file: str, sources: dict[str, str]) -> set[str]:
    """The Python files whose `named_data` holds a file. It parses only those that hold a part of its name or a `*`."""
    beside = [f for f in _data_files_in(sc.ROOT) if Path(f).parent == Path(file).parent]
    files = (file, *(f for f in beside if file in _named_beside(sc.ROOT, f)))
    parts = {"*", *(part for f in files for part in Path(f).parts)}
    return {s for s, text in sources.items() if any(p in text for p in parts) and _named_directly(s, files)}


@functools.cache
def _named_beside(checkout: Path, data: str) -> frozenset[str]:
    """The files beside a data file that it names, or whose name is its own plus an ending (`run.log.stages`)."""
    beside = [
        f
        for f in _data_files_in(checkout)
        if f != data and not f.endswith(".md") and Path(f).parent == Path(data).parent
    ]
    if not beside or data.endswith(".md"):
        return frozenset()
    found = {f for f in beside if f.startswith(f"{data}.")}
    try:
        text = (checkout / data).read_text()
    except UnicodeDecodeError:
        return frozenset(found)
    return frozenset(found | {f for f in beside if f'"{Path(f).name}"' in text or f"<{Path(f).name}>" in text})


def named_pages() -> frozenset[str]:
    """The tracked Markdown pages that some test file names, so a change to one can break that test."""
    return _named_pages_in(sc.ROOT)


@functools.cache
def _named_pages_in(root: Path) -> frozenset[str]:
    # The tests of the CI setup always run, so their example file names do not count.
    tests = [(root / f).read_text() for f in _test_files() if not f.startswith("tests/ci/")]
    return frozenset(page for page in _tracked_markdown() if any(names_data_file(text, page) for text in tests))


def _not_code(file: str) -> bool:
    if file.endswith(".md") and file in named_pages():
        return False
    return any(fnmatch.fnmatch(file, pattern) for pattern in NOT_CODE)


def always_runs(file: str) -> bool:
    """Whether a test file looks at the whole repository, so that every run runs it."""
    return any(file == entry or file.startswith(f"{entry}/") for entry in ALWAYS)


def is_paused(file: str) -> bool:
    """Whether tests/paused_model_tests.txt pauses a test file, so that no stage runs it."""
    return file in _paused_in(sc.ROOT)


@functools.cache
def _paused_in(checkout: Path) -> frozenset[str]:
    return sim_groups.paused(checkout)


def _split_tests() -> list[str]:
    """The tests that have their own CI stage (SIM_TESTS, SOLVE_TESTS and SMOKE_TESTS in the Makefile)."""
    return [t for v in ("SIM_TESTS", "SOLVE_TESTS", "SMOKE_TESTS") for t in sc.makefile_tests(v)]


def has_own_stage(file: str) -> bool:
    """Whether a test file runs in a split stage rather than in `unit`."""
    if file in sc.makefile_tests("UNIT_TESTS_IN_SPLIT_DIRS"):
        return False
    return any(file == s or file.startswith(f"{s}/") for s in _split_tests())


def _graph_files() -> tuple[Path, ...]:
    return _graph_files_in(sc.ROOT)


# Listed once per checkout: a selector run asks for these lists again for every plan and stage.
@functools.cache
def _graph_files_in(checkout: Path) -> tuple[Path, ...]:
    roots = [checkout / "tests", checkout / "src", *sorted((checkout / "packages").glob("*/src"))]
    return tuple(sorted(p for root in roots for p in root.rglob("*.py") if "__pycache__" not in p.parts))


def nodes() -> tuple[Path, ...]:
    """Every Python file that can stand between a changed file and a test, with the scripts that tests load."""
    return _nodes_in(sc.ROOT)


@functools.cache
def _nodes_in(checkout: Path) -> tuple[Path, ...]:
    others = [p for f in ("scripts", ".tekton", "images") for p in sorted((checkout / f).rglob("*.py"))]
    return (*_graph_files_in(checkout), *(p for p in others if "__pycache__" not in p.parts))


def _is_test(file: str) -> bool:
    return bool(re.search(r"(^|/)(test_[^/]*|[^/]*_test)\.py$", file)) and file.startswith("tests/")


def _test_files() -> tuple[str, ...]:
    return _test_files_in(sc.ROOT)


@functools.cache
def _test_files_in(checkout: Path) -> tuple[str, ...]:
    return tuple(
        sorted(
            str(p.relative_to(checkout)) for p in _graph_files_in(checkout) if _is_test(str(p.relative_to(checkout)))
        )
    )


def _sources() -> dict[str, str]:
    return {str(p.relative_to(sc.ROOT)): p.read_text() for p in _graph_files()}


def _referencing(file: str, sources: dict[str, str]) -> set[str]:
    """The Python files that stand for a changed data or deleted file.

    The test files whose text names it (a data file by its name, a deleted module by its stem, a fixture
    by its folder); failing that, any file that names it; failing that, a data file stands for the Python
    files in the directory that holds it.
    """
    path = Path(file)
    name = path.stem if path.suffix == ".py" else path.name
    holder = _fixture_folder(file)

    def naming(candidates: dict[str, str]) -> set[str]:
        return {
            f
            for f, text in candidates.items()
            if (names_data_file(text, file) if path.suffix == ".md" else name in text)
            or (holder and re.search(rf"[\"']{re.escape(holder)}[\"']", text))
        }

    # A test that names the file reads it; failing that, a module that names it, and the tests behind that.
    found = naming({f: t for f, t in sources.items() if _is_test(f)}) or naming(sources)
    if found or path.suffix == ".py":
        return found
    return {f for f in sources if Path(f).parent == path.parent}


# By checkout like the lists above: a test with a small checkout of its own must not leave its graph to the next test.
@functools.cache
def _dependents_in(checkout: Path) -> dict[str, set[str]]:
    dependents: dict[str, set[str]] = defaultdict(set)
    for path in _nodes_in(checkout):
        name = str(path.relative_to(checkout))
        for dependency in sc.dependencies(path):
            dependents[str(dependency.relative_to(checkout))].add(name)
    return dependents


def reached_tests(changed: list[str]) -> set[str]:
    """Every test file (of any stage) that imports or names a changed file, directly or not."""
    sources: dict[str, str] | None = None
    relevant: set[str] = set()
    for file in changed:
        if file.startswith(BUILD_RUN_DIR):
            relevant |= {f for f in _test_files() if f.startswith(f"{BUILD_RUN_TESTS}/")}
            continue
        if file in CONFIG_FILES or file.startswith(f"{sc.CONFIG_DIR}/") or _not_code(file):
            continue
        if file.endswith(".py") and (sc.ROOT / file).exists():
            relevant.add(file)
            continue
        sources = sources if sources is not None else _sources()
        relevant |= _referencing(file, sources)
        if not file.endswith(".py"):
            relevant |= _sources_naming(file, sources)
    dependents = _dependents_in(sc.ROOT)
    reached = set(relevant)
    todo = deque(relevant)
    while todo:
        for dependent in dependents[todo.popleft()]:
            if dependent not in reached:
                reached.add(dependent)
                todo.append(dependent)
    return {f for f in reached if _is_test(f)}


def affected(changed: list[str]) -> list[str]:
    """The unit test files to run for the changed files."""
    tests = {f for f in reached_tests(changed) if not has_own_stage(f) and not is_paused(f)}
    if any(f.startswith(SIM_SOURCE_PREFIX) for f in changed):
        tests |= {f for f in SIM_PINNED_TESTS if not has_own_stage(f) and not is_paused(f)}
    return sorted({*tests, *ALWAYS})


# Files that change how every test runs without being imported by one, so a master run that sees them runs in full.
FULL_RUN_FILES = {
    "ci.yaml",
    "Makefile",
    "uv.lock",
    "pyproject.toml",
    "flake.nix",
    "flake.lock",
    "tests/conftest.py",
    sim_groups.PAUSED_FILE,
}
FULL_RUN_PREFIXES = (".tekton/", "scripts/ci/", "tests/ci/")
# The image runs and their generator affect only the image builds, which tests/build checks.
BUILD_RUN_DIR = ".tekton/images/"
BUILD_RUN_TESTS = "tests/build"


def forces_full_run(file: str) -> bool:
    """Whether a changed file makes a master run cover every test: the CI config, the dependency files, the
    pytest configuration (any conftest.py) and the files this selector reads."""
    if file.startswith(BUILD_RUN_DIR):
        return False
    return file in FULL_RUN_FILES or file.startswith(FULL_RUN_PREFIXES) or Path(file).name == "conftest.py"


def stage_tests(stage: str) -> frozenset[str]:
    """The test files (or folders) a split stage runs; `sim` is the first shard of the simulator tests."""
    return _stage_tests_in(sc.ROOT, stage)


@functools.cache
def _stage_tests_in(checkout: Path, stage: str) -> frozenset[str]:
    # `checkout` only keys the cache: makefile_tests reads the Makefile of the current sc.ROOT.
    groups = {
        "sim": ["SIM_1_TESTS"],
        "sim-2": ["SIM_2_TESTS"],
        "sim-3": ["SIM_3_TESTS"],
        "sim-4": ["SIM_4_TESTS"],
        "sim-5": ["SIM_5_TESTS"],
        "sim-6": ["SIM_6_TESTS"],
        "sim-7": ["SIM_7_TESTS"],
        "sim-8": ["SIM_8_TESTS"],
        "sim-9": ["SIM_9_TESTS"],
        "sim-10": ["SIM_10_TESTS"],
        "sim-11": ["SIM_11_TESTS"],
        "sim-12": ["SIM_12_TESTS"],
        "sim-13": ["SIM_13_TESTS"],
        "sim-14": ["SIM_14_TESTS"],
        "sim-15": ["SIM_15_TESTS"],
        "sim-16": ["SIM_16_TESTS"],
        "sim-17": ["SIM_17_TESTS"],
        "sim-18": ["SIM_18_TESTS"],
        "sim-19": ["SIM_19_TESTS"],
        "sim-20": ["SIM_20_TESTS"],
        "sim-21": ["SIM_21_TESTS"],
        "sim-22": ["SIM_22_TESTS"],
        "sim-23": ["SIM_23_TESTS"],
        "sim-24": ["SIM_24_TESTS"],
        "sim-25": ["SIM_25_TESTS"],
        "sim-26": ["SIM_26_TESTS"],
        "sim-27": ["SIM_27_TESTS"],
        "sim-28": ["SIM_28_TESTS"],
        "sim-29": ["SIM_29_TESTS"],
        "sim-30": ["SIM_30_TESTS"],
        "sim-31": ["SIM_31_TESTS"],
        "sim-32": ["SIM_32_TESTS"],
        "sim-33": ["SIM_33_TESTS"],
        "sim-34": ["SIM_34_TESTS"],
        "sim-35": ["SIM_35_TESTS"],
        "sim-36": ["SIM_36_TESTS"],
        "sim-37": ["SIM_37_TESTS"],
        "sim-38": ["SIM_38_TESTS"],
        "sim-39": ["SIM_39_TESTS"],
        "sim-40": ["SIM_40_TESTS"],
        "sim-41": ["SIM_41_TESTS"],
        "sim-42": ["SIM_42_TESTS"],
        "sim-43": ["SIM_43_TESTS"],
        "sim-44": ["SIM_44_TESTS"],
        "sim-45": ["SIM_45_TESTS"],
        "sim-46": ["SIM_46_TESTS"],
        "sim-47": ["SIM_47_TESTS"],
        "sim-48": ["SIM_48_TESTS"],
        "sim-49": ["SIM_49_TESTS"],
        "sim-50": ["SIM_50_TESTS"],
        "sim-51": ["SIM_51_TESTS"],
        "sim-52": ["SIM_52_TESTS"],
        "sim-53": ["SIM_53_TESTS"],
        "sim-54": ["SIM_54_TESTS"],
        "sim-55": ["SIM_55_TESTS"],
        "sim-56": ["SIM_56_TESTS"],
        "sim-57": ["SIM_57_TESTS"],
        "sim-58": ["SIM_58_TESTS"],
        "sim-59": ["SIM_59_TESTS"],
        "sim-60": ["SIM_60_TESTS"],
        "sim-61": ["SIM_61_TESTS"],
        "sim-62": ["SIM_62_TESTS"],
        "sim-63": ["SIM_63_TESTS"],
        "sim-64": ["SIM_64_TESTS"],
        "sim-65": ["SIM_65_TESTS"],
        "sim-66": ["SIM_66_TESTS"],
        "sim-67": ["SIM_67_TESTS"],
        "sim-68": ["SIM_68_TESTS"],
        "sim-69": ["SIM_69_TESTS"],
        "sim-70": ["SIM_70_TESTS"],
        "sim-71": ["SIM_71_TESTS"],
        "sim-72": ["SIM_72_TESTS"],
        "sim-73": ["SIM_73_TESTS"],
        "sim-74": ["SIM_74_TESTS"],
        "sim-75": ["SIM_75_TESTS"],
        "sim-76": ["SIM_76_TESTS"],
        "sim-77": ["SIM_77_TESTS"],
        "sim-78": ["SIM_78_TESTS"],
        "sim-79": ["SIM_79_TESTS"],
        "sim-80": ["SIM_80_TESTS"],
        "sim-81": ["SIM_81_TESTS"],
        "sim-82": ["SIM_82_TESTS"],
        "sim-83": ["SIM_83_TESTS"],
        "sim-84": ["SIM_84_TESTS"],
        "sim-85": ["SIM_85_TESTS"],
        "sim-86": ["SIM_86_TESTS"],
        "sim-87": ["SIM_87_TESTS"],
        "sim-88": ["SIM_88_TESTS"],
        "sim-89": ["SIM_89_TESTS"],
        "sim-90": ["SIM_90_TESTS"],
        "sim-91": ["SIM_91_TESTS"],
        "sim-92": ["SIM_92_TESTS"],
        "sim-93": ["SIM_93_TESTS"],
        "sim-94": ["SIM_94_TESTS"],
        "sim-95": ["SIM_95_TESTS"],
        "sim-96": ["SIM_96_TESTS"],
        "sim-97": ["SIM_97_TESTS"],
        "sim-98": ["SIM_98_TESTS"],
        "sim-99": ["SIM_99_TESTS"],
        "sim-100": ["SIM_100_TESTS"],
        "sim-101": ["SIM_101_TESTS"],
        "sim-slow": ["SIM_SLOW_1_TESTS"],
        "sim-slow-2": ["SIM_SLOW_2_TESTS"],
        "sim-slow-3": ["SIM_SLOW_3_TESTS"],
        "sim-pipeline": ["SIM_PIPELINE_TESTS", "SMOKE_TESTS"],
        "solve": ["SOLVE_TESTS"],
    }
    return frozenset(t for variable in groups[stage] for t in sc.makefile_tests(variable) if not is_paused(t))


def _in_stage(file: str, stage: str) -> bool:
    def listed(entries: frozenset[str]) -> bool:
        return any(file == e or file.startswith(f"{e}/") for e in entries)

    return listed(stage_tests(stage))


def moved_in(stage: str, changed: list[str], base: str) -> set[str]:
    """The files a numbered simulator stage runs now and did not run at `base`.

    Adding, removing or growing a test file can move other files between the shards. The pass of the stage at `base`
    says nothing about a file that ran elsewhere then, and that other stage may have failed on it.
    """
    number = re.fullmatch(r"sim(?:-(\d+))?", stage)
    if number is None or not any(sim_groups.is_candidate(f) for f in changed):
        return set()
    return set(stage_tests(stage)) - set(sim_groups.shard_at(base, sc.ROOT)[int(number[1] or 1) - 1])


def master_selection(stage: str, changed: list[str], base: str | None = None) -> list[str] | None:
    """What a selective master run of `stage` runs for the files changed since the last full run.

    None means run the whole stage (a changed file forces a full run). An empty list means no test of
    the stage reaches a change. `unit` gets its test files; a split stage gets the test files it would run, and
    with `base`, the commit where it last passed, also the files that moved into it since.
    """
    if any(forces_full_run(f) for f in changed):
        return None
    if stage == "unit":
        return affected(changed)
    reached = {f for f in reached_tests(changed) if _in_stage(f, stage)}
    return sorted(reached | (moved_in(stage, changed, base) if base else set()))


SPLIT_STAGES = (
    "sim",
    "sim-2",
    "sim-3",
    "sim-4",
    "sim-5",
    "sim-6",
    "sim-7",
    "sim-8",
    "sim-9",
    "sim-10",
    "sim-11",
    "sim-12",
    "sim-13",
    "sim-14",
    "sim-15",
    "sim-16",
    "sim-17",
    "sim-18",
    "sim-19",
    "sim-20",
    "sim-21",
    "sim-22",
    "sim-23",
    "sim-24",
    "sim-25",
    "sim-26",
    "sim-27",
    "sim-28",
    "sim-29",
    "sim-30",
    "sim-31",
    "sim-32",
    "sim-33",
    "sim-34",
    "sim-35",
    "sim-36",
    "sim-37",
    "sim-38",
    "sim-39",
    "sim-40",
    "sim-41",
    "sim-42",
    "sim-43",
    "sim-44",
    "sim-45",
    "sim-46",
    "sim-47",
    "sim-48",
    "sim-49",
    "sim-50",
    "sim-51",
    "sim-52",
    "sim-53",
    "sim-54",
    "sim-55",
    "sim-56",
    "sim-57",
    "sim-58",
    "sim-59",
    "sim-60",
    "sim-61",
    "sim-62",
    "sim-63",
    "sim-64",
    "sim-65",
    "sim-66",
    "sim-67",
    "sim-68",
    "sim-69",
    "sim-70",
    "sim-71",
    "sim-72",
    "sim-73",
    "sim-74",
    "sim-75",
    "sim-76",
    "sim-77",
    "sim-78",
    "sim-79",
    "sim-80",
    "sim-81",
    "sim-82",
    "sim-83",
    "sim-84",
    "sim-85",
    "sim-86",
    "sim-87",
    "sim-88",
    "sim-89",
    "sim-90",
    "sim-91",
    "sim-92",
    "sim-93",
    "sim-94",
    "sim-95",
    "sim-96",
    "sim-97",
    "sim-98",
    "sim-99",
    "sim-100",
    "sim-101",
    "sim-slow",
    "sim-slow-2",
    "sim-slow-3",
    "sim-pipeline",
    "solve",
)
# A pull request spends about this long on its split-stage test files (the target of the pull request run).
PR_SECONDS = 480
# The cost of a file with no measured time: its number of test functions times this. A heavy JAX file
# costs far more (one compile can take minutes), so a measured time in `FILE_SECONDS_TABLE` wins.
SECONDS_PER_TEST = 6.5
# What each split stage costs before its first test: container start, venv sync, JAX import and collection.
# A stage with no files took 42 to 60 s in pull request runs; the plan charges it once per stage it uses.
STAGE_SECONDS = 45.0
# Measured seconds per test file, from the "test file times" lines of CI logs; refresh with `--record LOG`.
FILE_SECONDS_TABLE = Path(__file__).with_name("file_seconds.json")
# One pytest worker per this many measured seconds of test files: a selection a worker can finish in about
# this long needs no more, and a longer one splits across workers (up to the stage's cap).
WORKER_SECONDS = 90.0
_TIME_LINE = re.compile(r"^\s*(\d+(?:\.\d+)?)s (tests/\S+\.py)\s*$")


def measured_seconds() -> dict[str, float]:
    """The measured seconds of each test file in the table (empty when there is none)."""
    if not FILE_SECONDS_TABLE.is_file():
        return {}
    return {k: float(v) for k, v in json.loads(FILE_SECONDS_TABLE.read_text()).items()}


def parse_file_times(log: str) -> dict[str, float]:
    """The per-file seconds a CI log prints under "test file times"."""
    return {m.group(2): float(m.group(1)) for line in log.splitlines() if (m := _TIME_LINE.match(line))}


def record_file_times(log: str) -> None:
    """Merge the file times of a CI log into the table; the slower of an old and a new time is kept."""
    table = measured_seconds()
    for path, value in parse_file_times(log).items():
        table[path] = max(value, table.get(path, 0.0))
    FILE_SECONDS_TABLE.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n")


def file_cost(file: str, measured: dict[str, float] | None = None) -> float:
    """Seconds a file costs a pull request: its measured time, else the per-test estimate."""
    table = measured_seconds() if measured is None else measured
    if file in table:
        return table[file]
    return max(1, count_tests([file])) * SECONDS_PER_TEST


def _direct_imports(path: Path) -> set[str]:
    """The files a Python file imports itself: not their parent packages, not what those import."""
    return {str(f.relative_to(sc.ROOT)) for m in sc._imports(path) if (f := sc._module_file(m))}


def _direct_tests(changed: list[str]) -> list[str]:
    """Test files that changed, then those that import a changed Python file themselves."""
    changed_set = set(changed)
    own = [f for f in _test_files() if f in changed_set]
    imported = [
        f
        for f in _test_files()
        if f not in changed_set
        and any(c.endswith(".py") for c in changed_set)
        and _direct_imports(sc.ROOT / f) & changed_set
    ]
    return own + imported


def own_and_importing_tests(changed: list[str]) -> list[str]:
    """The test files that changed, import a changed file themselves, or name a changed data file."""
    data = [f for f in changed if not f.endswith(".py") and not f.endswith(".md")]
    named = {t for f in data for t in _referencing(f, _sources()) if _is_test(t)}
    return sorted({*_direct_tests(changed), *named})


def file_stage(file: str) -> str | None:
    """The split stage that runs a file (None when no split stage does)."""
    return next((s for s in SPLIT_STAGES if _in_stage(file, s)), None)


def pull_request_plan(changed: list[str], seconds: int = PR_SECONDS) -> tuple[list[str], list[str]]:
    """(run, skipped) split-stage test files of a pull request.

    A file is run when it changed or imports a changed file itself, unless the `Makefile` lists it in
    `MASTER_ONLY_TESTS`. Its cost is its measured time, else an
    estimate, plus `STAGE_SECONDS` the first time a file of its stage is picked. Files run in that order
    (changed test files first) until the time is used, and the rest are left to master.
    """
    master_only = set(sc.makefile_tests("MASTER_ONLY_TESTS"))
    direct = _direct_tests(changed)
    if any(c.startswith(SIM_SOURCE_PREFIX) for c in changed):
        direct += [f for f in SIM_PINNED_TESTS if f not in direct]
    pinned = set(SIM_PINNED_TESTS) if any(c.startswith(SIM_SOURCE_PREFIX) for c in changed) else set()
    picked = [f for f in direct if f not in master_only and any(_in_stage(f, s) for s in SPLIT_STAGES)]
    run: list[str] = []
    skipped: list[str] = []
    used = 0.0
    table = measured_seconds()
    started: set[str | None] = set()
    for f in picked:
        stage = file_stage(f)
        cost = file_cost(f, table) + (0.0 if stage in started else STAGE_SECONDS)
        if used + cost <= seconds or f in pinned or (not run and f in changed):
            run.append(f)
            started.add(stage)
            used += cost
        else:
            skipped.append(f)
    return run, skipped


def pull_request_selection(stage: str, changed: list[str]) -> list[str]:
    """The test files of a split stage that a pull request runs (see `pull_request_plan`)."""
    return sorted(f for f in pull_request_plan(changed)[0] if _in_stage(f, stage))


def script_test_files() -> list[str]:
    """Every script test in the checkout. The `Makefile` lists them all in `SCRIPT_TESTS`."""
    found = (sc.ROOT / "scripts").rglob("*_test.*")
    return sorted(str(p.relative_to(sc.ROOT)) for p in found if "__pycache__" not in p.parts)


def script_tests(changed: list[str]) -> list[str]:
    """The `scripts` stage test files a pull request runs: those that changed, that import a changed file, or
    whose source names a changed file under `scripts/`."""
    changed_set = set(changed)
    # Another script test that a test mentions is an example in it, not a script it runs.
    scripts = [f for f in changed if f.startswith("scripts/") and "_test." not in Path(f).name]
    selected = []
    for test in sc.makefile_tests("SCRIPT_TESTS"):
        path = sc.ROOT / test
        if not path.is_file():
            continue
        text = path.read_text()
        if changed_set & _script_closure(path) or any(names_data_file(text, f) for f in scripts):
            selected.append(test)
    return selected


def _script_closure(test: Path) -> set[str]:
    """A script test and the files it imports, directly or not.

    Imports are followed through every module, because these tests run under the system Python: a module far
    down the chain that needs a package fails them at import. A test run as a program also finds the modules
    in its own folder.
    """
    seen: set[Path] = set()
    todo = [test]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        if path.suffix != ".py":
            continue
        for module in sc._imports(path):
            parts = module.split(".")
            todo.extend(f for end in range(1, len(parts) + 1) if (f := sc._module_file(".".join(parts[:end]))))
            beside = test.parent / f"{parts[0]}.py"
            if beside.is_file():
                todo.append(beside)
    return {str(f.relative_to(sc.ROOT)) for f in seen}


def write_plan(directory: Path, changed: list[str]) -> list[str]:
    """Write the whole pull request plan at once: `DIR/unit`, `DIR/scripts` and `DIR/<split stage>`, one file per line.

    A split stage with nothing to run gets an empty file. Returns the files left to master. The stages then
    read their file (scripts/ci/fast-lane.sh) instead of each working out the same import graph again.
    """
    directory.mkdir(parents=True, exist_ok=True)
    run, left = pull_request_plan(changed)
    plan = {"unit": affected(changed), "scripts": script_tests(changed)}
    for stage in SPLIT_STAGES:
        plan[stage] = sorted(f for f in run if _in_stage(f, stage))
    for stage, files in plan.items():
        (directory / stage).write_text("".join(f"{f}\n" for f in files))
    return sorted(left)


def count_tests(files: list[str]) -> int:
    """How many test functions the files define (a directory counts its test files); parametrized cases count once."""
    total = 0
    for entry in files:
        target = sc.ROOT / entry
        for path in sorted(target.rglob("*.py")) if target.is_dir() else [target]:
            if _is_test(str(path.relative_to(sc.ROOT))):
                total += len(re.findall(r"^\s*(?:async )?def test_", path.read_text(), re.MULTILINE))
    return total


def measured_total(files: list[str], measured: dict[str, float] | None = None) -> float:
    """The summed measured seconds of the test files (a directory counts its test files; unmeasured files count 0)."""
    table = measured_seconds() if measured is None else measured
    total = 0.0
    for entry in files:
        target = sc.ROOT / entry
        for path in sorted(target.rglob("*.py")) if target.is_dir() else [target]:
            total += table.get(str(path.relative_to(sc.ROOT)), 0.0)
    return total


def workers(test_count: int, limit: int = MAX_WORKERS, seconds: float = 0.0) -> int:
    """pytest-xdist workers for a selection, from 1 to `limit` (at most MAX_WORKERS).

    One worker per 100 tests, and one per `WORKER_SECONDS` of measured test time: few slow tests need
    workers as much as many fast ones. The larger of the two counts wins.
    """
    wanted = max(-(-test_count // 100), math.ceil(seconds / WORKER_SECONDS))
    return max(1, min(MAX_WORKERS, limit, wanted))


def empty_stages() -> list[str]:
    """The split stages with no test file left to run: every file of theirs is paused."""
    return [s for s in SPLIT_STAGES if not stage_tests(s)]


def changed_files(base: str) -> list[str]:
    merge_base = subprocess.run(
        ["git", "merge-base", base, "HEAD"], cwd=sc.ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    out = subprocess.run(
        ["git", "diff", "--name-only", merge_base, "HEAD"], cwd=sc.ROOT, check=True, capture_output=True, text=True
    ).stdout
    return sorted(out.split())


def changed_files_since(commit: str) -> list[str]:
    """The files that differ between `commit` and HEAD (a master run's base is a commit, not a merge base)."""
    out = subprocess.run(
        ["git", "diff", "--name-only", commit, "HEAD"], cwd=sc.ROOT, check=True, capture_output=True, text=True
    ).stdout
    return sorted(out.split())


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--master"]:
        # --master STAGE BASE: `full`, or `selective` and then one test file per line.
        picked = master_selection(args[1], changed_files_since(args[2]), args[2])
        print("full" if picked is None else "\n".join(["selective", *picked]))
        raise SystemExit(0)
    if args[:1] == ["--record"]:
        # --record LOG: merge the "test file times" of a CI log into tests/ci/file_seconds.json.
        record_file_times(Path(args[1]).read_text())
        raise SystemExit(0)
    if args[:1] == ["--empty-stages"]:
        print("\n".join(empty_stages()))
        raise SystemExit(0)
    if args[:1] == ["--plan"]:
        # --plan DIR [BASE]: write every stage's selection into DIR, and print the files left to master once.
        changes = changed_files(args[2] if len(args) > 2 else "origin/master")
        for f in write_plan(Path(args[1]), changes):
            print(f"left to master (over the {PR_SECONDS} s of a pull request): {f}", file=sys.stderr)
        raise SystemExit(0)
    if args[:1] == ["--stage"]:
        # --stage STAGE [BASE]: the test files of a split stage that a pull request reaches, one per line.
        base = args[2] if len(args) > 2 else "origin/master"
        changes = changed_files(base)
        if args[1] == "scripts":
            print("\n".join(script_tests(changes)))
            raise SystemExit(0)
        print("\n".join(pull_request_selection(args[1], changes)))
        left = sorted(f for f in pull_request_plan(changes)[1] if _in_stage(f, args[1]))
        for f in left:
            print(f"left to master (over the {PR_SECONDS} s of a pull request): {f}", file=sys.stderr)
        raise SystemExit(0)
    selected = affected(changed_files(next((a for a in args if not a.startswith("--")), "origin/master")))
    if "--workers" in args:
        print(workers(count_tests(selected), seconds=measured_total(selected)))
    else:
        print("\n".join(selected))
