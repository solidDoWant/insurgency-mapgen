"""The round server's command line with and without a named theater."""

from mapgen.build import playtest as pt


def test_a_named_theater_is_set_before_the_map_loads() -> None:
    command = pt.round_server_command("ministry", theater="tug39")
    assert command[command.index("+mp_theater_override") + 1] == "tug39"
    assert command.index("+mp_theater_override") < command.index("+map")


def test_no_theater_leaves_the_command_line_unchanged() -> None:
    assert "+mp_theater_override" not in pt.round_server_command("ministry")
