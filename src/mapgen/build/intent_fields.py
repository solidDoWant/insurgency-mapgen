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
    # The brain picks the launcher, one under a barrel too, from the guns that the puppet reports.
    "throw_kind": "throw",
    "throw_area": "throw",
    # A press of use is a key of the command, which a door also sets.
    "use": "use",
    # Prone is the stance of the command.
    "prone": "stance",
    "lean": "lean",
    "fire_mode": "fire_mode",
    # The place in the gun list that level 1 names. A puppet carries two guns: 0 the primary, 1 the secondary.
    "switch_to": "weapon_place",
    "switch": "switch",
    "bipod": "bipod",
    "detonate": "detonate",
    "plant": "plant",
    "take_back": "take_back",
    "jump": "jump",
    "sights": "sights",
    "primitive_hold": "primitive_hold",
    "slide": "slide",
    "slide_off": "slide",
    "view_change": "view_change",
    # The brain sends the heights of the hit group for each stance: the plugin has no hit-group map.
    "aim_group": "aim_heights",
}

# Field of the wire's `Intent` that the arrays lack: the field of the arrays that the brain makes it from.
MADE_FROM: Final[dict[str, str]] = {"aim_heights": "aim_group", "weapon_place": "switch_to"}

# Field of the wire's `Intent` that the policy gives beside the arrays (`mapgen.sim.intent.LightOrders`): its wire key.
BESIDE: Final[dict[str, str]] = {"siderail": "siderail", "night_vision": "night_vision"}

# Field of the wire's `Intent` that only a model of the core sets (`mapgen.build.core_policy`): its wire key.
CORE_ONLY: Final[dict[str, str]] = {"fire_along_view": "fire_along_view", "throw_view": "throw", "knife": "knife"}

# Wire key that the plugin reads and no field of the wire's `Intent` holds yet, so no brain sends it.
PLUGIN_ONLY: Final[dict[str, str]] = {}

# Field: why no puppet needs it. These steer level 0 itself or the training, not the body.
NOT_NEEDED: Final[dict[str, str]] = {
    "urgency": "a weight that level 0 reads as an input; the body does nothing with it",
    "pickup": "level 0 walks to the item and turns the order into `use`",
    "aim_error": "only the simulator's stock bots set it; the brain draws the aim error of a puppet itself",
    "turn_rate": "only the simulator's stock bots set it; a puppet turns at the speed of a person",
    "move_next": "the area after the next one, which level 0 reads as its lookahead; the motor never reads it",
    "aim_path": "only the simulator's stock bots set it: how their aim point moves within a step",
    "hip": "only the simulator's stock bots set it; a puppet's sights follow `sights`",
}

# Field: what a puppet does instead, because the plugin does not carry the order out yet.
MISSING: Final[dict[str, str]] = {
    "breath": "the plugin neither holds the breath nor sends the gun's offset of a learned level 0 (`gunaim`) yet",
}

# Orders of the simulator that are not in its intent, by the place that holds them, and what a puppet does.
ELSEWHERE: Final[dict[str, str]] = {
    "suicide": "`suicide_order` of `mapgen.sim.jaxbatch`: only level 1 sets it; not in the intent",
    "shouts": "the game itself makes them, for a puppet too, when it reloads near a teammate or throws",
}
