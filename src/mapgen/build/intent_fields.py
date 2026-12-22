"""What the puppets do with each field of an intent.

The simulator's level 0 has more orders (`mapgen.sim.jaxmotor.IntentArrays`) than the driving plugin carries out. A
field that gets lost on the way changes how a trained bot plays in the engine, and nothing else shows it. So each field
of the arrays and of the wire's `Intent` is here: either with the wire key that the plugin reads, or with the reason why
it does not. `tests/build/test_intent_fields.py` compares this table with the two types, the brain and the plugin.
"""

from __future__ import annotations

from typing import Final

# Field: the key of the wire's intent (or of the command around it) that carries it, which the plugin reads.
READ: Final[dict[str, str]] = {
    # The brain turns the area into the next point of the way (`brain._wire_intent`): the plugin has no nav mesh.
    "move_to": "move_point",
    "has_move_point": "move_point",
    "move_point": "move_point",
    "crouch": "crouch",
    "aim_at": "aim_at",
    "has_aim_point": "aim_point",
    "aim_point": "aim_point",
    "fire": "fire",
    "speed": "speed",
    "primitive": "primitive",
    "primitive_point": "primitive",
    "primitive_side": "primitive",
    "reload": "reload",
    # `mapgen.build.puppet_throw` turns the kind and the area into view angles.
    # An underbarrel launcher is not fired yet: `switch` takes out an RPG-7 or an AT4 only.
    "throw_kind": "throw",
    "throw_area": "throw",
    # A press of use is a key of the command, which a door also sets.
    "use": "use",
    # Prone is the stance of the command.
    "prone": "stance",
    "lean": "lean",
    "fire_mode": "fire_mode",
    # The place in the gun list that level 1 names. A puppet carries two guns, so any place is a swap for the plugin.
    "switch_to": "weapon_switch",
    "switch": "switch",
    "bipod": "bipod",
    "primitive_hold": "primitive_hold",
    "slide": "slide",
    "slide_off": "slide",
    "view_change": "view_change",
    # The brain sends the heights of the hit group for each stance: the plugin has no hit-group map.
    "aim_group": "aim_heights",
}

# Field of the wire's `Intent` that the arrays lack: the field of the arrays that the brain makes it from.
MADE_FROM: Final[dict[str, str]] = {"aim_heights": "aim_group", "weapon_switch": "switch_to"}

# Field: why no puppet needs it. These steer level 0 itself or the training, not the body.
NOT_NEEDED: Final[dict[str, str]] = {
    "urgency": "a weight that level 0 reads as an input; the body does nothing with it",
    "pickup": "level 0 walks to the item and turns the order into `use`",
    "aim_error": "only the simulator's stock bots set it; the brain draws the aim error of a puppet itself",
    "move_next": "the area after the next one, which level 0 reads as its lookahead; the motor never reads it",
}

# Field: what a puppet does instead, because the plugin does not carry the order out yet.
MISSING: Final[dict[str, str]] = {
    "sights": "the plugin does not hold the aim button yet; a puppet shoots from the hip",
    "jump": "the plugin has no jump key yet, so a puppet stays on the ground; no policy jumps while the switch is off",
}

# Orders of the simulator that are not in its intent, by the place that holds them, and what a puppet does.
ELSEWHERE: Final[dict[str, str]] = {
    "weapon light and laser": "`siderail_order` of `mapgen.sim.jaxbatch`: off from the start and no policy sets it",
    "night vision goggles": "`night_vision_order` of `mapgen.sim.jaxbatch`: off from the start and no policy sets it",
    "shouts": "`mapgen.sim.voiceperception`: come with a reload or a throw, without an order",
    "C4 and its detonator": "no order in the intent yet; a puppet places no charge",
    "a throw order for a grenade launcher": "a puppet fires only rockets so; `switch` and `fire` work for all",
}
