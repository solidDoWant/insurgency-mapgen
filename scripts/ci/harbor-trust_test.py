#!/usr/bin/env python3
"""Tests scripts/ci/harbor-trust.sh: the bundle holds the system roots and the registrygate
CA, and a missing CA fails instead of falling back."""

import os
import pathlib
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent / "harbor-trust.sh"


class HarborTrust(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.system = self.dir / "system.crt"
        self.system.write_text("SYSTEM-ROOTS\n")
        self.bundle = self.dir / "bundle.crt"

    def run_script(self, gate_ca: pathlib.Path) -> subprocess.CompletedProcess[str]:
        cmd = f'. "{SCRIPT}" harbor.example "{gate_ca}" "{self.bundle}" && echo "SSL=$SSL_CERT_FILE"'
        return subprocess.run(
            ["sh", "-c", cmd],
            env={"PATH": os.environ["PATH"], "SYSTEM_CA_FILE": str(self.system)},
            capture_output=True,
            text=True,
        )

    def test_bundle_holds_system_roots_and_registrygate_ca(self) -> None:
        gate = self.dir / "ca.crt"
        gate.write_text("GATE-CA\n")
        res = self.run_script(gate)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(f"SSL={self.bundle}", res.stdout)
        self.assertEqual(self.bundle.read_text(), "SYSTEM-ROOTS\nGATE-CA\n")

    def test_missing_ca_fails_without_fallback(self) -> None:
        res = self.run_script(self.dir / "absent.crt")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("registrygate CA", res.stderr)
        self.assertNotIn("SSL=", res.stdout)
        self.assertFalse(self.bundle.exists())

    def test_empty_ca_fails(self) -> None:
        gate = self.dir / "ca.crt"
        gate.write_text("")
        self.assertNotEqual(self.run_script(gate).returncode, 0)


if __name__ == "__main__":
    unittest.main()
