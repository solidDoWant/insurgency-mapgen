"""Human traces, read by the `mapgen-trace` package (`packages/mapgen-trace`), re-exported here.

The reader, the validator and the Parquet copy live in that package so other projects can install
them without the simulator's dependencies; this module keeps mapgen's own callers on one name.
"""

from mapgen_trace import HumanTrace, TraceError, convert_trace, load_trace, parse, read_trace
from mapgen_trace.fields import UnknownFieldError

__all__ = ["HumanTrace", "TraceError", "UnknownFieldError", "convert_trace", "load_trace", "parse", "read_trace"]
