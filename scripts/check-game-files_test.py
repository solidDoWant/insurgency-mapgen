#!/usr/bin/env python3
"""Tests for check-game-files.py."""

import importlib.util
import pathlib
import sys
import unittest

sys.dont_write_bytecode = True
SPEC = importlib.util.spec_from_file_location(
    "check_game_files", pathlib.Path(__file__).with_name("check-game-files.py")
)
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


class CheckGameFiles(unittest.TestCase):
    def test_tracked_phy_file_is_reported_by_name(self):
        self.assertEqual(["models/props/crate.phy"], check.find_game_files(["README.md", "models/props/crate.phy"]))

    def test_every_game_suffix_is_reported(self):
        for suffix in check.GAME_SUFFIXES:
            with self.subTest(suffix=suffix):
                self.assertEqual(["a/x" + suffix.upper()], check.find_game_files(["a/x" + suffix.upper()]))

    def test_project_fixtures_and_source_files_pass(self):
        self.assertEqual([], check.find_game_files(["tests/fixtures/m/crate.phy", "src/mapgen/phy.py"]))

    def test_repository_tracks_no_game_files(self):
        self.assertEqual([], check.find_game_files(check.tracked_paths(pathlib.Path(__file__).resolve().parent.parent)))


if __name__ == "__main__":
    unittest.main()
