import io
import json
import math
from collections.abc import Iterator

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mapgen.analyze.output import SerializationError, dump, dumps, dumps_compact


def test_keys_are_sorted_and_output_ends_in_a_newline() -> None:
    data = dumps({"b": 1, "a": {"d": 2, "c": 3}})

    assert data == b'{\n  "a": {\n    "c": 3,\n    "d": 2\n  },\n  "b": 1\n}\n'


def test_floats_are_rounded_to_six_places_and_negative_zero_is_zero() -> None:
    assert json.loads(dumps({"x": 0.1 + 0.2, "y": -0.0000001, "z": 1 / 3})) == {"x": 0.3, "y": 0.0, "z": 0.333333}
    assert b"-0.0" not in dumps({"y": -0.0000001})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, {1, 2}, frozenset(), b"bytes", object()])
def test_values_without_a_stable_form_are_refused(value: object) -> None:
    with pytest.raises(SerializationError):
        dumps({"value": value})


def test_non_string_keys_are_refused() -> None:
    with pytest.raises(SerializationError):
        dumps({"value": {1: "one"}})


json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False, allow_infinity=False) | st.text(),
    lambda children: st.lists(children) | st.dictionaries(st.text(), children),
)


@given(st.dictionaries(st.text(), json_values))
def test_same_document_in_any_key_order_gives_the_same_bytes(document: dict[str, object]) -> None:
    reversed_order = dict(reversed(list(document.items())))

    assert dumps(document) == dumps(reversed_order)
    assert dumps(json.loads(dumps(document))) == dumps(document)


def _written(document: dict[str, object]) -> bytes:
    file = io.BytesIO()
    dump(document, file)
    return file.getvalue()


@given(st.lists(st.lists(json_values)), st.dictionaries(st.text(), json_values))
def test_a_document_with_iterators_is_written_as_the_bytes_of_its_lists(
    rows: list[list[object]], rest: dict[str, object]
) -> None:
    lists = {**rest, "rows": [{"row": row} for row in rows]}

    assert _written(lists) == dumps(lists)
    assert _written({**rest, "rows": ({"row": iter(row)} for row in rows)}) == dumps(lists)


def test_an_iterator_is_read_while_the_file_is_written() -> None:
    file = io.BytesIO()
    sizes: list[int] = []

    def rows() -> Iterator[str]:
        for _ in range(4):
            sizes.append(file.tell())
            yield "x" * 100_000

    dump({"rows": rows()}, file)

    assert sizes[-1] > 100_000


def test_a_value_without_a_stable_form_in_an_iterator_is_refused() -> None:
    with pytest.raises(SerializationError):
        dump({"rows": iter([1, math.nan])}, io.BytesIO())


def test_dumps_compact_matches_dumps_semantics_and_is_deterministic() -> None:
    doc = {"b": [0.1 + 0.2, -0.0000001, 1 / 3], "a": {"d": 2, "c": True, "e": None}}
    compact = dumps_compact(doc)
    assert compact == b'{"a":{"c":true,"d":2,"e":null},"b":[0.3,0.0,0.333333]}\n'
    assert json.loads(compact) == json.loads(dumps(doc))
    assert dumps_compact({"a": doc["a"], "b": doc["b"]}) == compact
    with pytest.raises(SerializationError):
        dumps_compact({"bad": math.nan})
    with pytest.raises(SerializationError):
        dumps_compact({"bad": {1: "one"}})
