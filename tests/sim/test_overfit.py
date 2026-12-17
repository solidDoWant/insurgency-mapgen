from mapgen.sim.overfit import overfit_gaps


def test_gap_is_positive_when_held_out_maps_do_worse() -> None:
    training = {"reach_rate_ladder": 0.9, "fall_rate_ladder": 0.1, "reach_rate": 0.8, "fall_rate": 0.0}
    holdout = {"reach_rate_ladder": 0.6, "fall_rate_ladder": 0.3, "reach_rate": 0.7, "fall_rate": 0.0}
    gaps = overfit_gaps(training, holdout)
    assert gaps["ladder"]["reach_rate_gap"] == 0.3
    assert gaps["ladder"]["fall_rate_gap"] == 0.2
    assert gaps["all"]["reach_rate_gap"] == 0.1
    assert gaps["ladder"]["reach_rate_training"] == 0.9
    assert gaps["ladder"]["reach_rate_holdout"] == 0.6


def test_gap_is_negative_when_held_out_maps_do_better() -> None:
    gaps = overfit_gaps(
        {"reach_rate_drop": 0.5, "fall_rate_drop": 0.4}, {"reach_rate_drop": 0.75, "fall_rate_drop": 0.1}
    )
    assert gaps["drop"]["reach_rate_gap"] == -0.25
    assert gaps["drop"]["fall_rate_gap"] == -0.3


def test_a_kind_one_split_never_played_has_no_gap() -> None:
    gaps = overfit_gaps({"reach_rate_stairs": 0.5}, {})
    assert gaps["stairs"]["reach_rate_gap"] is None
    assert gaps["stairs"]["reach_rate_holdout"] is None
    assert gaps["ladder"]["reach_rate_gap"] is None
