#!/usr/bin/env python3
"""Tests scripts/check-images.py: one good and one bad reference per file kind."""

import importlib.util
import pathlib
import sys
import unittest

sys.dont_write_bytecode = True
SCRIPT = pathlib.Path(__file__).resolve().parent / "check-images.py"
spec = importlib.util.spec_from_file_location("check_images", SCRIPT)
check_images = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_images)

GOOD_DIGEST = "@sha256:" + "a" * 64

CASES = [
    # (path, text, number of problems)
    ("a.py", f'COMPILE_IMAGE = "ghcr.io/x/compile:1{GOOD_DIGEST}"', 0),
    ("a.py", 'POSTGRES_IMAGE = "postgres:17"', 1),
    ("a.py", 'BASE_IMAGE: str = "docker.io/library/busybox"', 1),
    ("a.py", 'SERVER_IMAGE = "ghcr.io/x/y:1"', 1),
    ("a.py", f'BASE_IMAGE = "public.ecr.aws/docker/library/ubuntu:24.04{GOOD_DIGEST}"', 0),
    ("a.py", f'BASE_IMAGE = "public.ecr.aws/other/ubuntu:24.04{GOOD_DIGEST}"', 1),
    ("a.py", 'plan_image = "plan.png"', 0),
    ("a.py", 'LOCAL_IMAGE = "localhost:5001/x:1"', 0),
    ("a.yaml", f"image: quay.io/x/y:1{GOOD_DIGEST}", 0),
    ("a.yaml", "image: quay.io/x/y:1", 1),
    ("a.yaml", f"image: registry.k8s.io/pause:3{GOOD_DIGEST}", 1),
    ("a.yaml", f"          image: ghcr.io/gameservermanagers/steamcmd:ubuntu-24.04{GOOD_DIGEST}", 0),
    ("a.yaml", "          image: ubuntu", 1),
    ("a.yaml", "      - image: docker.io/library/ubuntu:24.04", 1),
    ("a.yaml", "      image: ${HARBOR_HOST}/insurgency-mapgen/client:r2", 0),
    ("Dockerfile", f"FROM quay.io/x/y:1{GOOD_DIGEST}", 0),
    ("Dockerfile", "FROM ubuntu:24.04", 1),
    ("Dockerfile", "FROM scratch", 0),
    ("Dockerfile", "ARG BASE_IMAGE=ubuntu:24.04\nFROM ${BASE_IMAGE}", 1),
    ("Dockerfile", f"ARG BASE_IMAGE=public.ecr.aws/docker/library/ubuntu:24.04{GOOD_DIGEST}\nFROM ${{BASE_IMAGE}}", 0),
    ("Dockerfile", f"FROM mirror.gcr.io/library/python:3.12{GOOD_DIGEST} AS build\nFROM build", 0),
    ("run.sh", "docker run --rm -e A=b busybox true", 1),
    ("run.sh", f"docker run --rm mirror.gcr.io/library/busybox:1{GOOD_DIGEST} true", 0),
    ("run.sh", 'docker build --tag "$image" .', 0),
    ("query.sql", "SELECT 1 FROM sessions", 0),
    ("notes.md", "image: ubuntu", 0),
]


class CheckImagesTest(unittest.TestCase):
    def test_cases(self):
        for path, text, want in CASES:
            with self.subTest(path=path, text=text):
                self.assertEqual(len(check_images.check_text(path, text)), want)


if __name__ == "__main__":
    unittest.main()
