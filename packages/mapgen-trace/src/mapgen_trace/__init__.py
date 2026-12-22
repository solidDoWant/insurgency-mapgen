"""Reader, validator and Parquet converter for human traces, with no dependency beyond pyarrow and ijson.

The format is in `docs/dev/human-trace.md`. `mapgen` re-exports this package as
`mapgen.sim.trace`, so there is one implementation; other projects install it alone
to check the traces they write.
"""

from mapgen_trace.fields import TraceError
from mapgen_trace.reader import convert_trace, load_trace, parse, read_trace
from mapgen_trace.record import SAMPLE_SECONDS, RoundRecord
from mapgen_trace.v2 import HumanTrace

__all__ = [
    "SAMPLE_SECONDS",
    "HumanTrace",
    "RoundRecord",
    "TraceError",
    "convert_trace",
    "load_trace",
    "parse",
    "read_trace",
]
