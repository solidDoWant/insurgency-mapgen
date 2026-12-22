"""Level 0's state of the learner's own bot, as level 1 sees it (`Level1Config.level0_state`).

Everything here is something the bot itself knows: its speed, its stance and whether the stance is changing, whether
its weapon is raised, its reload, its primitive and the hold left, its throw, its pickup and what level 0 did to its
last order (the conflict flag and the row one-hot of `mapgen.sim.level0order`). Nothing reads an enemy or the true
ammunition. With a level 0 plugged in, `read_level0` takes it from that level 0 and its motor. Without one the
learners move through the batch, not the motor, so the tracker (`OwnTrack`) plays the motor's timers from the orders
(stance change over `CROUCH_SECONDS` / `STAND_UP_SECONDS`, a lowered weapon for `RAISE_SECONDS` after a sprint, a
primitive from its start for its hold) and reads the reload off the gun hook.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0order
from mapgen.sim.jaxmotor import (
    CROUCH_SECONDS,
    NO_PRIMITIVE,
    PEEK,
    RAISE_SECONDS,
    STAND_UP_SECONDS,
    idle_intents,
    primitive_seconds,
)
from mapgen.sim.limits import SPRINT_ABOVE
from mapgen.sim.movement import RUN_SPEED

# The conflict rules of every learner in one compiled call.
_resolve_all = jax.jit(jax.vmap(level0order.resolve))

# `own_primitive_state`
PRIMITIVE_NONE, PRIMITIVE_UNDER_WAY, PRIMITIVE_DONE = 0, 1, 2


class OwnLevel0(NamedTuple):
    """R x L arrays (`conflict_rows` R x L x `level0order.ROW_WIDTH`); each field is an `Observation` field."""

    own_speed: Any
    own_crouch: Any
    own_prone: Any
    stance_changing: Any
    weapon_lowered: Any
    raise_in: Any
    reloading: Any
    reload_left: Any
    primitive_kind: Any
    primitive_state: Any
    hold_left: Any
    throwing: Any
    pickup_status: Any
    conflict_flag: Any
    conflict_rows: Any
    round_in_play: Any
    in_weapon_lower_zone: Any


# The fields of `OwnLevel0` that are the bot's own state (the last two are map knowledge).
LEVEL0_OWN_FIELDS: Final = OwnLevel0._fields[:-2]


def read_level0(
    learners: dict[str, Any], *, crouched: Any, prone: Any, fresh: Any, now: float, reload_left: Any, in_play: Any
) -> OwnLevel0:
    """What the bots know of their own level-0 state at `now` from the level 0 that plays them: `learners` is
    `mapgen.sim.level0hook.Level0Hook.learners_now`, `crouched` and `prone` (R x L) are the batch's. A bot that has
    come back to life since the last tick (`fresh`, R x L) has a fresh body: nothing under way."""
    motor, carry = learners["motor"], learners["carry"]
    zero = np.zeros(fresh.shape, np.float32)

    def left_until(when: Any) -> np.ndarray[Any, Any]:
        return (
            zero if when is None else np.where(fresh, 0.0, np.maximum(np.asarray(when) - now, 0.0)).astype(np.float32)
        )

    raise_in, changing = left_until(motor.weapon_ready_at), left_until(motor.stance_until)
    kind = np.where(fresh, NO_PRIMITIVE, np.asarray(motor.primitive)).astype(np.int32)
    on, hold = kind != NO_PRIMITIVE, np.asarray(motor.primitive_hold)
    speed = jnp.minimum(level0order.ordered_speed(carry.last_order), RUN_SPEED)
    left = np.asarray(primitive_seconds(kind, speed, hold)) - (now - np.asarray(motor.primitive_since))
    done = left <= 1e-6
    # The hold starts when a peeking bot is out: until then all of it is left.
    left = np.where(kind == PEEK, np.minimum(left, hold), left)
    flag = np.where(fresh, level0order.KEPT, np.asarray(carry.flag)).astype(np.int32)
    kept = np.arange(level0order.ROW_WIDTH) == 0
    reload_left = np.asarray(reload_left, np.float32)
    return OwnLevel0(
        own_speed=jnp.asarray(
            np.where(fresh, 0.0, np.linalg.norm(learners["velocity"][..., :2], axis=-1) / RUN_SPEED).astype(np.float32)
        ),
        # The batch's mark is about the height of the eye, so it is set for a prone bot too.
        own_crouch=jnp.asarray(np.asarray(crouched, bool) & ~np.asarray(prone, bool)),
        own_prone=jnp.asarray(np.asarray(prone, bool)),
        stance_changing=jnp.asarray(changing > 1e-6),
        weapon_lowered=jnp.asarray(raise_in > 1e-6),
        raise_in=jnp.asarray(raise_in),
        reloading=jnp.asarray(reload_left > 0),
        reload_left=jnp.asarray(reload_left),
        primitive_kind=jnp.asarray(kind),
        primitive_state=jnp.asarray(
            np.where(on, np.where(done, PRIMITIVE_DONE, PRIMITIVE_UNDER_WAY), PRIMITIVE_NONE).astype(np.int32)
        ),
        hold_left=jnp.asarray(np.where(on & ~done, left, 0.0).astype(np.float32)),
        throwing=jnp.asarray(~fresh & np.asarray(carry.throwing, bool)),
        pickup_status=jnp.asarray(np.where(fresh, level0order.PICKUP_NONE, np.asarray(carry.pickup_status))),
        conflict_flag=jnp.asarray(flag),
        conflict_rows=jnp.asarray(np.where(fresh[..., None], kept, np.asarray(carry.row, bool))),
        round_in_play=jnp.asarray(np.asarray(in_play, bool)),
        in_weapon_lower_zone=jnp.asarray(zero > 0),
    )


class OwnTrack:
    """The learners' timers, advanced once per decision step with the orders that step played."""

    def __init__(self, rounds: int, learners: int) -> None:
        shape = (rounds, learners)
        self.crouch = np.zeros(shape, bool)
        self.stance_until = np.zeros(shape, np.float32)
        self.lowered_until = np.zeros(shape, np.float32)
        self.speed = np.zeros(shape, np.float32)
        self.primitive = np.full(shape, NO_PRIMITIVE, np.int32)
        self.primitive_side = np.ones(shape, np.int32)
        self.primitive_since = np.zeros(shape, np.float32)
        self.primitive_hold = np.zeros(shape, np.float32)
        self.sprint_time = np.zeros(shape, np.float32)
        # The same from the order on, also while the bot still speeds up.
        self._sprint_ordered = np.zeros(shape, np.float32)
        # The last time the bot had sprinted up to, as in `level0hook.Level0Carry`: -1 before any sprint of its life.
        self.sprinted_at = np.full(shape, -1.0, np.float32)
        # The pickup state level 0 reported last (`report_pickup`).
        self.pickup_status = np.full(shape, level0order.PICKUP_NONE, np.int32)
        self.last: Any = None

    def report_pickup(self, status: Any) -> None:
        """Keep level 0's `pickup_status` (R x L, `mapgen.sim.level0order` PICKUP_*): the rows read it until the next
        report."""
        self.pickup_status = np.asarray(status, np.int32).reshape(self.pickup_status.shape).copy()

    def advance(self, orders: Any, moved: Any, now: float, dt: float, died: Any = None) -> None:
        """Play one step of `dt` seconds that ended at `now`: `orders` (a `HeadOrders` of R x L arrays) and `moved`
        (R x L: how far each learner went, in units). A learner in `died` (R x L) respawned in the step: its jump
        is not movement, so its speed is zero and its timers start over."""
        if died is not None:
            died = np.asarray(died, bool)
            moved = np.where(died, 0.0, np.asarray(moved))
            self.crouch = np.where(died, False, self.crouch)
            self.stance_until = np.where(died, 0.0, self.stance_until).astype(np.float32)
            self.lowered_until = np.where(died, 0.0, self.lowered_until).astype(np.float32)
            self.primitive = np.where(died, NO_PRIMITIVE, self.primitive).astype(np.int32)
        crouch = np.asarray(orders.crouch, bool)
        change = crouch != self.crouch
        seconds = np.where(crouch, CROUCH_SECONDS, STAND_UP_SECONDS)
        self.stance_until = np.where(change, now - dt + seconds, self.stance_until).astype(np.float32)
        self.crouch = crouch
        self.speed = (np.asarray(moved) / dt).astype(np.float32)
        sprinting = self.speed > SPRINT_ABOVE
        ordered = (np.asarray(orders.speed) > SPRINT_ABOVE) & ~crouch & (self.speed > 0)
        self._sprint_ordered = np.where(ordered | sprinting, self._sprint_ordered + dt, 0.0).astype(np.float32)
        self.sprint_time = np.where(sprinting, self._sprint_ordered, 0.0).astype(np.float32)
        if died is not None:
            self.sprint_time = np.where(died, 0.0, self.sprint_time).astype(np.float32)
            self._sprint_ordered = np.where(died, 0.0, self._sprint_ordered).astype(np.float32)
            self.sprinted_at = np.where(died, -1.0, self.sprinted_at).astype(np.float32)
        self.sprinted_at = np.where(self.sprint_time > 0, now, self.sprinted_at).astype(np.float32)
        self.lowered_until = np.where(sprinting, now + RAISE_SECONDS, self.lowered_until).astype(np.float32)
        prim = np.asarray(orders.primitive, np.int32)
        side = np.asarray(orders.primitive_side, np.int32)
        hold = np.asarray(orders.primitive_hold, np.float32)
        same = (prim == self.primitive) & (side == self.primitive_side) & (hold == self.primitive_hold)
        restart = (prim != NO_PRIMITIVE) & ~same
        self.primitive_since = np.where(restart, now - dt, self.primitive_since).astype(np.float32)
        self.primitive, self.primitive_side, self.primitive_hold = prim, side, hold
        self.last = orders

    def read(self, now: float, position: Any, reload_left: Any, in_play: Any, by_round: Any = None) -> OwnLevel0:
        """What the bots know of their own level-0 state at `now`. `by_round` (R x L) is whether each bot's gun reloads
        a round at a time."""
        shape = self.crouch.shape
        zero = np.zeros(shape, np.float32)
        changing = self.stance_until > now + 1e-6
        raise_in = np.maximum(self.lowered_until - now, 0.0).astype(np.float32)
        on = self.primitive != NO_PRIMITIVE
        elapsed = now - self.primitive_since
        done = on & (elapsed >= self.primitive_hold)
        state = np.where(on, np.where(done, PRIMITIVE_DONE, PRIMITIVE_UNDER_WAY), PRIMITIVE_NONE).astype(np.int32)
        left = np.where(on & ~done, self.primitive_hold - elapsed, 0.0).astype(np.float32)
        reload_left = np.asarray(reload_left, np.float32)
        flag, rows = self._conflict(now, position, reload_left > 0, by_round)
        return OwnLevel0(
            own_speed=jnp.asarray(self.speed / RUN_SPEED),
            own_crouch=jnp.asarray(self.crouch),
            own_prone=jnp.asarray(zero > 0),  # only a level 0 carries out a prone order
            stance_changing=jnp.asarray(changing),
            weapon_lowered=jnp.asarray(raise_in > 0),
            raise_in=jnp.asarray(raise_in),
            reloading=jnp.asarray(reload_left > 0),
            reload_left=jnp.asarray(reload_left),
            primitive_kind=jnp.asarray(self.primitive),
            primitive_state=jnp.asarray(state),
            hold_left=jnp.asarray(left),
            throwing=jnp.asarray(zero > 0),
            pickup_status=jnp.asarray(self.pickup_status),
            conflict_flag=flag,
            conflict_rows=rows,
            round_in_play=jnp.asarray(np.asarray(in_play, bool)),
            in_weapon_lower_zone=jnp.asarray(zero > 0),
        )

    def _conflict(self, now: float, position: Any, reloading: Any, by_round: Any = None) -> tuple[Any, Any]:
        """The flag and the row one-hot level 0 gives the last order, for each learner. The rows read the bot's
        sprint time and the end of its last sprint, its raised weapon and the reload under way; a bot has no throw or
        pickup under way here."""
        if self.last is None:
            shape = self.crouch.shape
            return jnp.zeros(shape, jnp.int32), jnp.zeros((*shape, level0order.ROW_WIDTH), jnp.bool_).at[..., 0].set(
                True
            )
        o = self.last
        n = self.crouch.size

        def flat(x: Any, *tail: int) -> Any:
            return jnp.asarray(x).reshape(n, *tail)

        idle = idle_intents(n)
        has_point = flat(o.has_aim_point)
        intents = idle._replace(
            crouch=flat(o.crouch),
            fire=flat(o.fire),
            has_aim_point=has_point,
            aim_point=flat(o.aim_point, 3),
            speed=flat(o.speed),
            primitive=flat(o.primitive),
            primitive_point=flat(o.aim_point, 3),
            primitive_side=flat(o.primitive_side),
            reload=flat(o.reload),
            throw_kind=flat(o.throw_kind),
            throw_area=flat(o.throw_area),
        )
        order = level0order.order_from_intents(
            intents,
            primitive_hold=flat(o.primitive_hold),
            has_pickup=jnp.zeros(n, jnp.bool_),
            pickup_point=jnp.zeros((n, 3), jnp.float32),
            pickup_status=jnp.zeros(n, jnp.int32),
        )
        ctx = level0order.OrderContext(
            now=jnp.full(n, now, jnp.float32),
            position=flat(position, 3),
            round_by_round=(
                jnp.zeros(n, jnp.bool_) if by_round is None else jnp.asarray(np.asarray(by_round, bool).reshape(n))
            ),
            weapon_lowered=jnp.asarray((self.lowered_until > now).reshape(n)),
            draw_ready_at=jnp.zeros(n, jnp.float32),
            throw_point=jnp.zeros((n, 3), jnp.float32),
            sprint_time=jnp.asarray(self.sprint_time.reshape(n)),
            throwing=jnp.zeros(n, jnp.bool_),
            throw_kind=jnp.full(n, -1, jnp.int32),
            throw_area=jnp.full(n, -1, jnp.int32),
            reloading=jnp.asarray(np.asarray(reloading).reshape(n)),
            # The stock theater's default; this observation does not read the theater's key.
            allow_reload_sprint=jnp.zeros(n, jnp.bool_),
            sprint_released=jnp.asarray(level0order.sprint_just_released(now, self.sprinted_at).reshape(n)),
        )
        _, flag, rows = _resolve_all(order, ctx)
        shape = self.crouch.shape
        return flag.reshape(shape), rows.reshape(*shape, level0order.ROW_WIDTH)


__all__ = [
    "LEVEL0_OWN_FIELDS",
    "PRIMITIVE_DONE",
    "PRIMITIVE_NONE",
    "PRIMITIVE_UNDER_WAY",
    "OwnLevel0",
    "OwnTrack",
    "read_level0",
]
