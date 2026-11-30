from mapgen.analyze import registered
from mapgen.analyze.limits import EDICT_LIMIT, LUMP_LIMITS


def test_analyzer_is_registered_and_reads_the_bsp() -> None:
    analyzer = registered()["bsp-limits"]
    assert analyzer.inputs == ("bsp",)


def test_engine_limits_match_the_sdk_header() -> None:
    limits = {item.name: item.limit for item in LUMP_LIMITS}
    assert limits["brushes"] == 8192
    assert limits["texinfo"] == 12288
    assert limits["planes"] == 65536
    assert limits["lightmap_data"] == 16 * 1024 * 1024
    assert EDICT_LIMIT == 2048
