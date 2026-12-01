"""The committed corpus ranges were made from the corpus on this machine."""

from pathlib import Path

import pytest

from mapgen.corpus.manifest import MANIFEST_NAME, read_manifest
from mapgen.generate.corpus_ranges import committed, manifest_sha256

pytestmark = pytest.mark.corpus


def test_committed_corpus_ranges_match_the_corpus_manifest(corpus_dir: Path) -> None:
    ranges = committed()
    assert ranges["manifest_sha256"] == manifest_sha256(corpus_dir / MANIFEST_NAME), (
        "corpus_ranges.json is stale: run `make corpus-ranges` and commit the result"
    )
    assert ranges["maps"] == sorted({item.map_name for item in read_manifest(corpus_dir)})
