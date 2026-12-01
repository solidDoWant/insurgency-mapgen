"""The round server's SourceMod install: pinned versions, checksums, and the plugin."""

import re
import shutil
import subprocess
from pathlib import Path

import pathspec
import pytest

from mapgen.build import playtest as pt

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
        "mapgen_telemetry pos uid=%d team=%d x=%.1f y=%.1f z=%.1f t=%.2f",
    ):
        assert line in source
    assert "#define SAMPLE_SECONDS 5.0" in source
    readme = (SOURCEMOD / "README.md").read_text()
    for event in ("stage_start", "stage_end", "captured", "destroyed", "pos"):
        assert f"`{event} " in readme


def test_the_plugin_compiles_with_spcomp(tmp_path: Path) -> None:
    spcomp = shutil.which("spcomp64") or shutil.which("spcomp")
    if spcomp is None:
        pytest.skip("spcomp is not on PATH; the image build compiles the plugin")
    output = tmp_path / "mapgen_telemetry.smx"
    result = subprocess.run(
        [spcomp, "-o", str(output), str(SOURCEMOD / "mapgen_telemetry.sp")], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.stat().st_size > 0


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


def test_dockerignore_keeps_every_path_the_dockerfile_copies_from_the_repository() -> None:
    ignore = pathspec.GitIgnoreSpec.from_lines((ROOT / ".dockerignore").read_text().splitlines())
    copied: list[str] = []
    for line in DOCKERFILE.read_text().splitlines():
        words = line.split()
        if not words or words[0] != "COPY" or any(w.startswith("--from") for w in words):
            continue
        copied += [w for w in words[1:-1] if not w.startswith("--")]
    assert "images/builder/sourcemod/SHA256SUMS" in copied
    for source in copied:
        path = ROOT / source
        files = [p for p in path.rglob("*") if p.is_file()] if path.is_dir() else [path]
        for f in files:
            rel = f.relative_to(ROOT).as_posix()
            if "__pycache__" in rel or rel.endswith((".bsp", ".nav", ".vpk")):
                continue
            assert not ignore.match_file(rel), f"{rel} is excluded by .dockerignore"
