"""The map spec: a hand-written YAML description of a checkpoint map, and its linter."""

from mapgen.spec.lint import lint_file, lint_text
from mapgen.spec.model import Finding, Spec, parse_spec

__all__ = ["Finding", "Spec", "lint_file", "lint_text", "parse_spec"]
