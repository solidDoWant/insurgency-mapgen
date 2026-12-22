#!/usr/bin/env python3
"""Tests scripts/ci/builder-image-tag.sh against throwaway git repositories, and that its
input list matches the path filter of the builder image run."""

import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
SCRIPT_SRC = ROOT / "scripts" / "ci" / "builder-image-tag.sh"
PUSH_RUN = ROOT / ".tekton" / "images" / "builder-push.yaml"
CHART_RUN = ROOT / ".tekton" / "chart-push.yaml"


def git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


class BuilderImageTag(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = pathlib.Path(tmp.name)
        git(self.repo, "init", "-q")
        script = self.repo / "scripts" / "ci" / "builder-image-tag.sh"
        script.parent.mkdir(parents=True)
        script.write_bytes(SCRIPT_SRC.read_bytes())
        script.chmod(0o755)
        self.script = script

    def commit(self, path: str, text: str) -> str:
        file = self.repo / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
        git(self.repo, "add", path)
        git(self.repo, "commit", "-q", "-m", path)
        return git(self.repo, "rev-parse", "HEAD")

    def tag(self) -> str:
        return subprocess.run(
            [str(self.script)], cwd=self.repo, check=True, capture_output=True, text=True
        ).stdout.strip()

    def test_commit_that_changes_an_input_gets_its_own_tag(self) -> None:
        sha = self.commit("src/a.py", "1")
        self.assertEqual(self.tag(), f"sha-{sha[:12]}")

    def test_commit_that_changes_no_input_uses_the_earlier_image(self) -> None:
        sha = self.commit("src/a.py", "1")
        self.commit("deploy/chart/values.yaml", "x")
        self.commit(".tekton/chart-push.yaml", "y")
        self.assertEqual(self.tag(), f"sha-{sha[:12]}")

    def test_newest_input_commit_wins(self) -> None:
        self.commit("uv.lock", "1")
        sha = self.commit("images/compile/bin/tool", "2")
        self.commit("README.md", "3")
        self.assertEqual(self.tag(), f"sha-{sha[:12]}")

    def test_every_input_path_counts(self) -> None:
        for path in [
            "images/builder/Dockerfile",
            "images/image.mk",
            ".tekton/images/builder-push.yaml",
            ".tekton/images/generate.py",
            "pyproject.toml",
        ]:
            sha = self.commit(path, path)
            self.assertEqual(self.tag(), f"sha-{sha[:12]}", path)

    def test_other_images_run_files_are_not_inputs(self) -> None:
        sha = self.commit("src/a.py", "1")
        self.commit(".tekton/images/client-push.yaml", "x")
        self.assertEqual(self.tag(), f"sha-{sha[:12]}")

    def test_inputs_match_the_builder_image_run_filter(self) -> None:
        listed = re.search(r"INPUTS=\(\n(.*?)\n\)", SCRIPT_SRC.read_text(), re.S)
        assert listed
        script_paths = {p.strip() for p in listed.group(1).splitlines()}
        filt = set(re.findall(r'"([^"]+)"\.pathChanged\(\)', PUSH_RUN.read_text()))
        self.assertEqual(script_paths, {p.removesuffix("/***") for p in filt})

    def test_chart_run_skips_commits_that_rebuild_the_image(self) -> None:
        cel = re.search(
            r"on-cel-expression: >-\n(.*?)\n    pipelinesascode.tekton.dev/max", CHART_RUN.read_text(), re.S
        )
        assert cel
        excluded = cel.group(1).split("!(")[1]
        image_paths = set(re.findall(r'"([^"]+)"\.pathChanged\(\)', PUSH_RUN.read_text()))
        self.assertEqual(set(re.findall(r'"([^"]+)"\.pathChanged\(\)', excluded)), image_paths)

    def test_chart_is_published_from_the_image_run_after_the_build(self) -> None:
        text = PUSH_RUN.read_text()
        self.assertLess(text.index('make "$(params.target)"'), text.index("./scripts/ci/publish-chart-run.sh"))
        self.assertNotIn("sleep", CHART_RUN.read_text())


if __name__ == "__main__":
    unittest.main()
