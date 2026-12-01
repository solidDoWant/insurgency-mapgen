"""Every COPY and ADD source of an image's Dockerfile exists in its build context and survives
the context's .dockerignore. Images build only on master pushes, so a bad COPY would otherwise
show up late."""

import re
from pathlib import Path

import pathspec
import pytest

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "images"
DOCKERFILES = sorted(IMAGES.glob("*/Dockerfile"))


def build_context(image_dir: Path) -> Path:
    """The BUILD_CONTEXT of the image's Makefile, else the image's own directory (image.mk)."""
    makefile = (image_dir / "Makefile").read_text()
    match = re.search(r"^BUILD_CONTEXT\s*[:?]?=\s*\$\(abspath\s+([^)\s]+)\)\s*$", makefile, re.M)
    if match:
        return (image_dir / match.group(1)).resolve()
    assert not re.search(r"^BUILD_CONTEXT\b", makefile, re.M), "unsupported BUILD_CONTEXT form"
    return image_dir


def copy_sources(dockerfile: Path) -> list[str]:
    """Sources of COPY and ADD instructions that read from the build context."""
    text = re.sub(r"\\\n", " ", dockerfile.read_text())
    sources: list[str] = []
    for line in text.splitlines():
        words = line.split()
        if not words or words[0].upper() not in ("COPY", "ADD"):
            continue
        flags = [w for w in words[1:] if w.startswith("--")]
        if any(f.startswith("--from") for f in flags):
            continue
        sources += [w for w in words[1:-1] if not w.startswith("--")]
    return sources


def test_every_image_has_a_dockerfile_to_check() -> None:
    assert {p.parent.name for p in DOCKERFILES} >= {"builder", "client", "compile"}


def test_the_builder_context_is_the_repository_root() -> None:
    assert build_context(IMAGES / "builder") == ROOT
    assert build_context(IMAGES / "compile") == IMAGES / "compile"


@pytest.mark.parametrize("dockerfile", DOCKERFILES, ids=lambda p: p.parent.name)
def test_copy_sources_exist_and_are_not_excluded_by_dockerignore(dockerfile: Path) -> None:
    context = build_context(dockerfile.parent)
    ignore_file = context / ".dockerignore"
    lines = ignore_file.read_text().splitlines() if ignore_file.exists() else []
    ignore = pathspec.GitIgnoreSpec.from_lines(lines)
    sources = copy_sources(dockerfile)
    assert sources, "the Dockerfile copies nothing from its context"
    for source in sources:
        path = context / source
        assert path.exists(), f"{source} does not exist in the build context"
        files = [p for p in path.rglob("*") if p.is_file()] if path.is_dir() else [path]
        for f in files:
            rel = f.relative_to(context).as_posix()
            if "__pycache__" in rel or rel.endswith((".bsp", ".nav", ".vpk")):
                continue
            assert not ignore.match_file(rel), f"{rel} is excluded by .dockerignore"
