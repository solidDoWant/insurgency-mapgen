"""The training return curve on the stage page reads the stage's own episodes when the run logged them."""

from mapgen.report.site import _has_own_return, _train_points


def test_training_return_reads_own_return_when_logged() -> None:
    rows = [{"step": 1, "return": -55.0, "own_return": -7.0}, {"step": 2, "return": -50.0, "own_return": -6.0}]
    assert _train_points(rows, "return") == ((1.0, -7.0), (2.0, -6.0))
    assert _has_own_return(rows)


def test_training_return_of_an_older_run_falls_back_to_the_whole_batch() -> None:
    rows = [{"step": 1, "return": -55.0}, {"step": 2, "return": -50.0}]
    assert _train_points(rows, "return") == ((1.0, -55.0), (2.0, -50.0))
    assert not _has_own_return(rows)


def test_other_metrics_are_not_replaced_by_own_return() -> None:
    rows = [{"step": 1, "loss": 3.0, "own_return": -7.0}]
    assert _train_points(rows, "loss") == ((1.0, 3.0),)
