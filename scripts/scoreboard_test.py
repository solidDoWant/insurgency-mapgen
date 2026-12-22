#!/usr/bin/env python3
"""Tests scripts/scoreboard.sh when its pytest run is killed by the timeout."""

import os
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


class TimedOutRun(unittest.TestCase):
    def test_killed_pytest_is_reported_as_timed_out_and_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bindir = pathlib.Path(tmp) / "bin"
            bindir.mkdir()
            # A `uv` that never finishes stands in for a pytest run that hangs.
            fake = bindir / "uv"
            fake.write_text("#!/usr/bin/env bash\nsleep 60\n")
            fake.chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = f"{bindir}:{env['PATH']}"
            env["SCOREBOARD_TIMEOUT"] = "1s"
            env["SCOREBOARD_OUT"] = str(pathlib.Path(tmp) / "out")
            env["PHASE"] = "1"
            env["RUN_CAPPED_QUEUE"] = str(pathlib.Path(tmp) / "queue")
            result = subprocess.run(
                [str(ROOT / "scripts" / "scoreboard.sh")],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
        output = result.stdout + result.stderr
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn("TIMED OUT", output)
        self.assertNotIn("not run", output)
        self.assertNotIn("passing 0/", output)


if __name__ == "__main__":
    unittest.main()
