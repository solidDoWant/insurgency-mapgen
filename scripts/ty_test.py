#!/usr/bin/env python3
"""Tests scripts/ty.py on a stand-in ty."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().with_name("ty.py")
spec = importlib.util.spec_from_file_location("ty_runner", SCRIPT)
assert spec is not None and spec.loader is not None
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

MAPS = """\
7f0000000000-7f0000001000 rw-p 00000000 00:00 0
7f0000001000-7f0000002000 r--p 00000000 00:2a 12  /nix/store/abc-glibc-2.42/lib/libc.so.6
7f0000002000-7f0000003000 r--p 00000000 00:2a 13  {loader}
7ffc00000000-7ffc00001000 r-xp 00000000 00:00 0   [vdso]
"""


class Ty(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = pathlib.Path(folder.name)

    def maps(self, loader: str) -> pathlib.Path:
        path = self.dir / "maps"
        path.write_text(MAPS.format(loader=loader))
        return path

    def test_the_loader_is_the_one_this_process_runs_on(self) -> None:
        loader = "/nix/store/abc-glibc-2.42/lib/ld-linux-x86-64.so.2"
        self.assertEqual(loader, runner.loader(self.maps(loader)))

    def test_there_is_no_loader_without_a_map_or_with_another_libc(self) -> None:
        self.assertIsNone(runner.loader(self.dir / "missing"))
        self.assertIsNone(runner.loader(self.maps("/lib/ld-musl-x86_64.so.1")))

    def test_ty_starts_through_the_loader_when_there_is_one(self) -> None:
        self.assertEqual(
            ["/ld", "/venv/bin/ty", "check", "src"], runner.command("/venv/bin/ty", ["check", "src"], "/ld")
        )
        self.assertEqual(["/venv/bin/ty", "check"], runner.command("/venv/bin/ty", ["check"], None))

    def test_no_ty_on_the_path_is_an_error_that_says_how_to_run_it(self) -> None:
        env = {**os.environ, "PATH": str(self.dir)}
        done = subprocess.run([sys.executable, str(SCRIPT), "check"], env=env, capture_output=True, text=True)
        self.assertEqual(127, done.returncode)
        self.assertIn("uv run --locked python scripts/ty.py", done.stderr)


if __name__ == "__main__":
    unittest.main()
