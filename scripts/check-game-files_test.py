#!/usr/bin/env python3
"""Tests for check-game-files.py."""

import importlib.util
import pathlib
import sys
import tempfile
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

    def test_elf_binary_is_refused(self):
        self.assertEqual("ELF binary", check.content_problem(b"\x7fELF\x01\x01\x01" + bytes(64)))

    def test_pe_binary_is_refused(self):
        data = bytearray(0x100)
        data[:2] = b"MZ"
        data[0x3C:0x40] = (0x80).to_bytes(4, "little")
        data[0x80:0x84] = b"PE\0\0"
        self.assertEqual("PE binary", check.content_problem(bytes(data)))

    def test_text_starting_with_mz_passes(self):
        self.assertIsNone(check.content_problem(b"MZ is the DOS header magic." + bytes(0x80)))

    def _listing(self, lines, address_format):
        return "".join(address_format.format(0x690FB0 + 4 * i) + "mov    %eax,%ebx\n" for i in range(lines)).encode()

    def test_objdump_listing_at_the_limit_is_refused(self):
        listing = self._listing(20, "  {:x}:\t")
        self.assertEqual("disassembly listing (20 address lines)", check.content_problem(listing))

    def test_radare2_listing_is_refused(self):
        listing = self._listing(20, "0x{:08x}      89d8           ")
        self.assertIsNotNone(check.content_problem(listing))

    def test_quote_one_line_below_the_limit_passes(self):
        self.assertIsNone(check.content_problem(self._listing(19, "  {:x}:\t")))

    def test_numbered_lines_and_dict_literals_pass(self):
        text = "".join(f"    {i}: value_{i},\n" for i in range(200)).encode()
        self.assertIsNone(check.content_problem(text))

    def test_tracked_binary_is_reported_by_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "lib").mkdir()
            (root / "lib/server_srv.so").write_bytes(b"\x7fELF" + bytes(60))
            (root / "README.md").write_text("notes\n")
            self.assertEqual(
                [("lib/server_srv.so", "ELF binary")],
                check.find_content_problems(root, ["README.md", "lib/server_srv.so"]),
            )

    def test_repository_tracks_no_binaries_or_listings(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        self.assertEqual([], check.find_content_problems(root, check.tracked_paths(root)))


if __name__ == "__main__":
    unittest.main()
