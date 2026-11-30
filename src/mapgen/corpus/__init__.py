"""The official map corpus: a directory outside the repository, one subdirectory per map, and MANIFEST.json."""

import os
from pathlib import Path

DEFAULT_CORPUS = Path("/workspace/corpus")
CORPUS_ENV = "MAPGEN_CORPUS"


def default_corpus_dir() -> Path:
    """The corpus directory: $MAPGEN_CORPUS when set, else /workspace/corpus."""
    override = os.environ.get(CORPUS_ENV)
    return Path(override) if override else DEFAULT_CORPUS
