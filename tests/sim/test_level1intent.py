"""The intent error: the route point level 0 is graded against, and the path and aim errors measured from it."""

from __future__ import annotations

import numpy as np

from mapgen.sim.level1intent import IntentTrace, RoutePoint, aim_errors, path_errors

ALL = np.ones((1, 1), bool)


def test_the_route_point_moves_from_the_start_to_the_end_point_at_the_ordered_pace() -> None:
    route = RoutePoint()
    end = np.array([[[100.0, 0.0, 0.0]]])
    pace = np.array([[50.0]])
    start = np.array([[[0.0, 0.0, 0.0]]])
    np.testing.assert_allclose(route.at(end, pace, start, 0.0), [[[0.0, 0.0, 0.0]]])
    np.testing.assert_allclose(route.at(end, pace, start + 5.0, 1.0), [[[50.0, 0.0, 0.0]]])
    # It stops at the end point.
    np.testing.assert_allclose(route.at(end, pace, start + 5.0, 3.0), [[[100.0, 0.0, 0.0]]])


def test_a_new_end_point_restarts_the_route_from_where_the_bot_stands() -> None:
    route = RoutePoint()
    pace = np.array([[10.0]])
    route.at(np.array([[[100.0, 0.0, 0.0]]]), pace, np.array([[[0.0, 0.0, 0.0]]]), 0.0)
    moved = route.at(np.array([[[40.0, 40.0, 0.0]]]), pace, np.array([[[40.0, 0.0, 0.0]]]), 2.0)
    np.testing.assert_allclose(moved, [[[40.0, 0.0, 0.0]]])
    np.testing.assert_allclose(
        route.at(np.array([[[40.0, 40.0, 0.0]]]), pace, np.array([[[40.0, 0.0, 0.0]]]), 3.0), [[[40.0, 10.0, 0.0]]]
    )


def test_an_order_with_no_end_point_has_no_route_point() -> None:
    route = RoutePoint()
    got = route.at(np.full((1, 1, 3), np.nan), np.array([[10.0]]), np.zeros((1, 1, 3)), 1.0)
    assert np.isnan(got).all()


def test_the_path_error_is_the_distance_to_the_route_point_in_units() -> None:
    # The route point is 25 units on after half a second; the bot is at x 0 and 60 aside: 25 and 60 give 65.
    point = RoutePoint()
    point.at(np.array([[[100.0, 0.0, 0.0]]]), np.array([[50.0]]), np.zeros((1, 1, 3)), 0.0)
    route = point.at(np.array([[[100.0, 0.0, 0.0]]]), np.array([[50.0]]), np.zeros((1, 1, 3)), 0.5)
    trace = IntentTrace(
        position=np.array([[[0.0, 60.0, 0.0]]]),
        route_point=route,
        aim_point=np.full((1, 1, 3), np.nan),
        view_yaw=np.zeros((1, 1)),
    )
    np.testing.assert_allclose(path_errors(trace, ALL), [65.0])


def test_the_aim_error_is_the_angle_between_the_view_and_the_bearing_to_the_aim_point() -> None:
    trace = IntentTrace(
        position=np.zeros((1, 1, 3)),
        route_point=np.full((1, 1, 3), np.nan),
        aim_point=np.array([[[10.0, 10.0, 0.0]]]),
        view_yaw=np.array([[100.0]]),
    )
    # The bearing is 45 degrees; the view is at 100.
    np.testing.assert_allclose(aim_errors(trace, ALL), [55.0])
