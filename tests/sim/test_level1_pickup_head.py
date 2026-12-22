"""Level 1's pickup head: it names one known item, level 0 gets the item's place, and a `not found` takes the item
off the head's choices."""

from __future__ import annotations

import hashlib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1heads
from mapgen.sim.jaxdrops import GRENADE, ItemTables
from mapgen.sim.level0hook import scripted_level0
from mapgen.sim.level0order import PICKUP_DONE, PICKUP_NONE, PICKUP_NOT_FOUND, PICKUP_UNDER_WAY
from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1env import Level0Plug, Level1Env, Observation
from mapgen.sim.level1heads import HEAD_SIZES, head_masks, scripted_choices
from mapgen.sim.level1learned import LearnedLevel1Policy, action_with_heads, flat_input
from tests.sim.test_level0hook import _fixture_field
from tests.sim.test_level1env import _config, _region_map, _tables

ROWS = 6
CAPACITY = 20
ITEM = (5.0, 0.0, 0.0)


@pytest.fixture
def pickups_played(monkeypatch: pytest.MonkeyPatch) -> None:
    """The head as it is once a level presses use at the item: every known slot is a choice."""
    monkeypatch.setattr(level1heads, "PICKUPS_PLAYED", True)


def _env(**kw: Any) -> Level1Env:
    return Level1Env(_region_map(), _config(0, heads=True, area_rows=ROWS, **kw), 3, explosive_tables=_tables())


def _items(rounds: int) -> ItemTables:
    """One grenade lying at `ITEM` in every round."""
    kind = np.zeros((rounds, CAPACITY), np.int32)
    pos = np.zeros((rounds, CAPACITY, 3), np.float32)
    kind[:, 0] = GRENADE
    pos[:, 0] = ITEM
    count = np.zeros((rounds, CAPACITY), np.int32)
    count[:, 0] = 1
    zeros = np.zeros((rounds, CAPACITY), np.int32)
    return ItemTables(kind=kind, pos=pos, gun=zeros, rounds=zeros, count=count, grenade_kind=zeros)


def _seen_by_all(env: Level1Env) -> Observation:
    """Every bot of the learners has seen the grenade; the observation after that."""
    rounds, learners = np.asarray(env.observation().alive).shape
    visible = np.zeros((rounds, learners, CAPACITY), bool)
    visible[:, :, 0] = True
    env.known_items().see_items(_items(rounds), visible, np.zeros((rounds, learners, 3)), env.time)
    return env.observation()


def _logits(shape: tuple[int, ...], pickup: int | None, urgency: bool) -> dict[str, Any]:
    """Even logits on every head (the urgency head's only with `urgency`); with `pickup`, the pickup head strongly
    prefers that choice."""
    logits = {n: jnp.zeros((*shape, k), jnp.float32) for n, k in HEAD_SIZES.items() if n != "urgency" or urgency}
    if pickup is None:
        del logits["pickup"]
    else:
        logits["pickup"] = jnp.zeros((*shape, HEAD_SIZES["pickup"])).at[..., pickup].set(10.0)
    return logits


def _decide(env: Level1Env, obs: Observation, pickup: int | None) -> None:
    shape = np.asarray(obs.alive).shape
    env.set_action(action_with_heads(obs, jnp.zeros(shape, jnp.int32), _logits(shape, pickup, env.config.urgency)))


def test_the_head_may_only_choose_none_while_no_level_takes_the_item() -> None:
    env = _env(contract=True)
    obs = _seen_by_all(env)
    assert np.asarray(obs.item_known)[..., 0].all()
    mask = np.asarray(head_masks(obs)["pickup"])
    assert mask[..., 0].all()
    assert not mask[..., 1:].any()
    _decide(env, obs, pickup=1)
    assert not env.pickup_orders()[0].any()


@pytest.mark.usefixtures("pickups_played")
def test_the_pickup_head_sends_level_0_to_where_the_bot_saw_the_item_it_named() -> None:
    env = _env(contract=True)
    obs = _seen_by_all(env)
    mask = np.asarray(head_masks(obs)["pickup"])
    assert mask.shape[-1] == HEAD_SIZES["pickup"]
    assert mask[..., :2].all()
    assert not mask[..., 2:].any()
    _decide(env, obs, pickup=1)
    has_pickup, point = env.pickup_orders()
    assert has_pickup.all()
    np.testing.assert_allclose(point, np.broadcast_to(ITEM, point.shape), atol=1e-3)


@pytest.mark.usefixtures("pickups_played")
def test_choosing_none_or_an_empty_slot_gives_no_pickup_order() -> None:
    env = _env(contract=True)
    obs = _seen_by_all(env)
    _decide(env, obs, pickup=0)
    assert not env.pickup_orders()[0].any()
    # Slot 2 is empty: its mask removes it, so even a strong preference picks something else.
    _decide(env, env.observation(), pickup=3)
    assert not env.pickup_orders()[0].any()


@pytest.mark.usefixtures("pickups_played")
def test_after_not_found_with_no_new_sighting_the_pickup_head_has_no_choice_at_that_item() -> None:
    env = _env(contract=True)
    obs = _seen_by_all(env)
    _decide(env, obs, pickup=1)
    status = np.full(env.pickup_orders()[0].shape, PICKUP_NONE, np.int32)
    status[0, 0] = PICKUP_NOT_FOUND
    env.report_pickup_status(status)
    has_pickup, _ = env.pickup_orders()
    assert not has_pickup[0, 0]
    assert has_pickup.sum() == has_pickup.size - 1
    # At the next decision the marked slot is no choice of the head, and the same preference names no item.
    mask = np.asarray(head_masks(env.observation())["pickup"])
    assert mask[0, 0].tolist() == [True, False, False, False, False]
    assert mask[..., 1].sum() == mask[..., 1].size - 1
    _decide(env, env.observation(), pickup=1)
    has_pickup, _ = env.pickup_orders()
    assert not has_pickup[0, 0]
    assert has_pickup.sum() == has_pickup.size - 1
    # The decision removed the slot from the bot's memory.
    assert np.asarray(env.observation().item_known)[0, 0].sum() == 0.0


@pytest.mark.usefixtures("pickups_played")
def test_a_done_pickup_ends_the_order_and_keeps_the_slot() -> None:
    env = _env(contract=True)
    _decide(env, _seen_by_all(env), pickup=1)
    status = np.full(env.pickup_orders()[0].shape, PICKUP_DONE, np.int32)
    env.report_pickup_status(status)
    assert not env.pickup_orders()[0].any()
    assert np.asarray(head_masks(env.observation())["pickup"])[..., 1].all()


def test_the_scripted_stand_in_and_a_net_without_the_head_choose_no_pickup() -> None:
    env = _env(contract=True)
    obs = _seen_by_all(env)
    assert not np.asarray(scripted_choices(obs).pickup).any()
    _decide(env, obs, pickup=None)
    assert not env.pickup_orders()[0].any()


def _digest_of_a_learned_run() -> str:
    """A short run of a learned level 1 with every head but the pickup's, contract off: the observation's int and bool
    leaves raw, its floats and the positions rounded to 4 places (two compiled programs may differ in the last bits)."""
    env = _env(contract=False)
    obs = env.observation()
    net = AreaNet(action_heads=True)
    params = net.init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, flat_input(obs))
    env.play(LearnedLevel1Policy(params, net), seconds=1.0)
    digest = hashlib.sha256()
    for leaf in (*jax.tree_util.tree_leaves(env.observation()), env.batch.positions):
        value = np.asarray(leaf)
        digest.update(np.round(value, 4).tobytes() if value.dtype.kind == "f" else value.tobytes())
    return digest.hexdigest()


def test_with_the_contract_off_a_learned_run_is_byte_identical_to_before_the_pickup_head() -> None:
    assert not any(
        "pickup" in k for k in AreaNet(action_heads=True).init(jax.random.PRNGKey(0), *_net_inputs())["params"]
    )
    assert _digest_of_a_learned_run() == DIGEST_BEFORE_THE_PICKUP_HEAD


def _net_inputs() -> tuple[Any, Any, Any]:
    obs = _env(contract=False).observation()
    return obs.area_features, obs.area_mask, flat_input(obs)


# The digest of `_digest_of_a_learned_run` on the code before the pickup head existed.
# Re-pinned when every bot of both teams began to move through the motor and block its enemies:
# the opponents' positions change, the pickup head does not. Re-pinned again when a passive opponent began to hold
# its fire and an idle scripted bot to stay where it stands. Re-pinned again when level 1 began to play level 0's gun
# and level 0's sight: the bots' rounds and who sees whom change, the pickup head does not. Re-pinned again when every
# level-1 round with combat began to hit by hit group: the health and deaths change, the pickup head does not.
# Re-pinned again when a bot that owns its view began to walk slower to the side and back: the positions change, the
# pickup head does not. Re-pinned again when a fire cycle began to play in whole game ticks: the rounds change, the
# pickup head does not. Re-pinned again when the training waves got a random draw of their own: the net reads other wave
# values, so one bot uses another explosive. With the old wave values the run still gives the digest it had before.
# Re-pinned again when a bot began to speed up by the weight it carries.
# Re-pinned again when the input gained columns and the primitive head lost its strafe choices: the random network has
# other weights and chooses other goals.
DIGEST_BEFORE_THE_PICKUP_HEAD = "bad13325389a8b1fbf99ba3025bc6c28317aeef59b1e9105196e4d4dc420a6b5"


def _hooked_env(contract: bool) -> Level1Env:
    config = _config(0, heads=True, area_rows=ROWS, contract=contract)
    return Level1Env(
        _region_map(),
        config,
        3,
        explosive_tables=_tables(),
        level0=Level0Plug(scripted_level0),
        hull_field=_fixture_field(),
    )


def _carry_status(env: Level1Env) -> np.ndarray[Any, Any]:
    """R x L: the pickup status in the level-0 carry of the hook (`pickup_progress`)."""
    hook, own = env._level0_hook, env.batch.hook_state[0]
    assert hook is not None
    tree = jax.tree_util.tree_unflatten(hook._tree, [own[n] for n in hook._names])
    return np.asarray(tree["carry"].pickup_status)


@pytest.mark.usefixtures("pickups_played")
def test_a_pickup_order_reaches_level_0_in_the_hook_and_shows_under_way() -> None:
    env = _hooked_env(contract=True)
    _decide(env, _seen_by_all(env), pickup=1)
    own = env.batch.hook_state[0]
    assert np.asarray(own["pickup.has"]).all()
    assert (np.asarray(own["pickup.kind"]) == GRENADE).all()
    np.testing.assert_allclose(own["pickup.point"], np.broadcast_to(ITEM, own["pickup.point"].shape), atol=1e-3)
    env.play(None, seconds=0.5)
    hook = env._level0_hook
    assert hook is not None
    status = _carry_status(env)
    assert (status == PICKUP_UNDER_WAY).all()


def test_a_bot_with_no_pickup_order_has_no_pickup_in_the_hook() -> None:
    env = _hooked_env(contract=True)
    _decide(env, _seen_by_all(env), pickup=0)
    own = env.batch.hook_state[0]
    assert not np.asarray(own["pickup.has"]).any()
    assert (np.asarray(own["pickup.kind"]) == -1).all()
    env.play(None, seconds=0.5)
    hook = env._level0_hook
    assert hook is not None
    assert (_carry_status(env) == PICKUP_NONE).all()


def test_with_the_contract_off_the_hook_state_has_no_pickup_leaves() -> None:
    own = _hooked_env(contract=False).batch.hook_state[0]
    assert not [k for k in own if k.startswith("pickup.")]
