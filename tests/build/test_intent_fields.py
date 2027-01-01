"""Every field of an intent is read by the driving plugin, or `mapgen.build.intent_fields` says why not."""

from __future__ import annotations

import dataclasses
import re

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.build.brain import _intent
from mapgen.build.intent_fields import BESIDE, CORE_ONLY, MADE_FROM, MISSING, NOT_NEEDED, PLUGIN_ONLY, READ
from mapgen.sim._jaxmotor_kinematics import IntentArrays, idle_intents
from mapgen.sim.intent import PRIMITIVES, Intent, LightOrders
from tests.build.puppet_source import SOURCEMOD, puppet_source

FIELDS = set(IntentArrays._fields) | {f.name for f in dataclasses.fields(Intent)}


def plugin_keys() -> set[str]:
    """The keys that the plugin takes out of the wire's intent and keeps, and the command's throw, stance and use."""
    source = puppet_source() + (SOURCEMOD / "mapgen_orders.inc").read_text()
    assert "ReadOrders(intent, client)" in source
    assert "ReadThrow(command, client)" in source
    assert 'command.GetBool("use")' in source
    starts = [source.index(f"bool {name}(JSONObject ") for name in ("ReadIntent", "OrdersReload", "ReadOrders")]
    body = "".join(source[start : source.index("\n}\n", start)] for start in starts)
    keys = set(re.findall(r'intent\.Get\w*\("(\w+)"', body))
    return (keys | set(re.findall(r'ReadOptional\w+\(intent, "(\w+)"', body)) | {"throw", "stance", "use"}) - {
        "schema_version",
        "aim_error",
    }


def test_every_field_of_an_intent_is_read_or_has_a_reason() -> None:
    named = [*READ, *NOT_NEEDED, *MISSING]
    assert len(named) == len(set(named)), "a field stands in two tables"
    assert set(named) == FIELDS - set(MADE_FROM) - set(BESIDE) - set(CORE_ONLY)
    assert set(BESIDE) == set(LightOrders._fields)
    assert set(MADE_FROM.values()) <= set(READ)
    assert all((NOT_NEEDED | MISSING).values())


def test_the_plugin_reads_just_the_keys_of_the_table() -> None:
    assert plugin_keys() == {*READ.values(), *BESIDE.values(), *CORE_ONLY.values(), *PLUGIN_ONLY.values()}


def test_the_brain_passes_on_each_field_the_plugin_reads() -> None:
    idle = jax.tree_util.tree_map(lambda leaf: jnp.asarray(leaf)[None], idle_intents(1))
    # The command's throw is not part of the wire's intent, so look at the intent the brain starts from.
    # A field that has an effect only together with others is set with them.
    together = {
        "move_point": ("has_move_point",),
        "aim_point": ("has_aim_point",),
        "primitive_point": ("primitive",),
        "primitive_side": ("primitive",),
        "throw_area": ("throw_kind",),
        "slide_off": ("slide",),
    }
    peek = PRIMITIVES.index("peek") + 1
    for name in READ:
        base = idle._replace(**{k: jnp.ones_like(getattr(idle, k)) for k in together.get(name, ())})
        if name == "primitive_hold":
            base = base._replace(primitive=jnp.full_like(idle.primitive, peek))
        leaf = getattr(base, name)
        # A field that is None in the idle intent is an order nobody gives. A view change has a yaw and a pitch.
        value = np.zeros((1, 1, 2) if name == "view_change" else (1, 1), np.int32) if leaf is None else np.asarray(leaf)
        other = ~value if value.dtype == bool else np.full_like(value, -1 if name == "primitive_side" else 1)
        reference = _intent(base, 0)
        assert _intent(base._replace(**{name: jnp.asarray(other)}), 0) != reference, f"the brain drops {name}"
