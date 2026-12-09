"""The builder image's tag follows the commit, and other images keep their revision tags."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")


def image_name(image: str, *arguments: str) -> str:
    result = subprocess.run(
        ["make", "-C", str(ROOT / "images" / image), "print-image-name", *arguments],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_builder_tag_is_twelve_hex_digits_of_the_commit() -> None:
    assert re.fullmatch(r"insurgency-mapgen/builder:sha-[0-9a-f]{12}", image_name("builder"))


def test_builder_tag_can_be_set_by_ci() -> None:
    assert (
        image_name("builder", "IMAGE_TAG=sha-0123456789ab", "CONTAINER_REGISTRY=h/p") == "h/p/builder:sha-0123456789ab"
    )


def test_other_images_keep_their_revision_tag() -> None:
    assert re.fullmatch(r"insurgency-mapgen/compile:r\d+", image_name("compile"))


def test_builder_push_run_tags_by_revision_and_watches_the_code() -> None:
    run = (ROOT / ".tekton/images/builder-push.yaml").read_text()
    assert 'IMAGE_TAG="sha-$(echo $(params.revision) | cut -c1-12)"' in run
    for path in ("src/***", "pyproject.toml", "uv.lock"):
        assert f'"{path}".pathChanged()' in run


def test_build_context_excludes_game_files() -> None:
    ignore = (ROOT / ".dockerignore").read_text().splitlines()
    assert "*" in ignore
    for pattern in ("**/*.bsp", "**/*.nav", "**/*.vpk"):
        assert pattern in ignore


def test_image_installs_xvfb_and_xauth_for_the_x64_server() -> None:
    dockerfile = (ROOT / "images" / "builder" / "Dockerfile").read_text()
    install = re.search(r"^pkgs=\((.*?)\)", dockerfile, re.S | re.M)
    assert install is not None
    packages = install.group(1).split()
    assert "xvfb" in packages
    assert "xauth" in packages


def test_dockerfile_retries_each_download_step_three_times() -> None:
    dockerfile = (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert "seq 30" not in dockerfile
    assert dockerfile.count("seq 3)") == 2
