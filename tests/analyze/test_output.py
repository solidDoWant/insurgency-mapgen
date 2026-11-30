import json
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mapgen.analyze.output import SerializationError, dumps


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
