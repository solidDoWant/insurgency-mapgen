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
    # An underbarrel launcher is not fired yet: a puppet cannot switch to it.
    "throw_kind": "throw",
    "throw_area": "throw",
}

# Field: why no puppet needs it. These steer level 0 itself or the training, not the body.
NOT_NEEDED: Final[dict[str, str]] = {
    "urgency": "a weight that level 0 reads as an input; the body does nothing with it",
    "move_next": "the area after the next one, which level 0 reads as its lookahead; the motor never reads it",
    "slide_off": "the switch of a training stage: the plugin starts no slide at all",
}

# Field: what a puppet does instead, because the plugin does not carry the order out yet.
MISSING: Final[dict[str, str]] = {
    "pickup": "the brain never sets it; a puppet picks nothing up",
    "slide": "the brain drops it; a puppet neither sprints nor slides",
    "view_change": "the brain drops it; the plugin turns the view to the aim target with its own rule",
    "lean": "the brain drops it; a puppet stands upright",
    "aim_group": "the brain drops it; the plugin aims at the same point of every target",
    "switch": "the brain drops it; a puppet keeps the gun in its hands",
    "weapon_switch": "the brain drops it; a puppet keeps the gun in its hands",
    "fire_mode": "the brain drops it; the plugin switches a gun that fires a burst to one round for each press",
    "prone": "the brain drops it; a puppet stands or crouches",
    "bipod": "the brain drops it; a puppet never deploys one",
}

# Orders of the simulator that are not in its intent, by the place that holds them, and what a puppet does.
ELSEWHERE: Final[dict[str, str]] = {
    "weapon light and laser": "`siderail_order` of `mapgen.sim.jaxbatch`: off from the start and no policy sets it",
    "night vision goggles": "`night_vision_order` of `mapgen.sim.jaxbatch`: off from the start and no policy sets it",
    "shouts": "`mapgen.sim.voiceperception`: come with a reload or a throw, without an order",
    "sights": "no order in the simulator; a puppet shoots from the hip",
}
