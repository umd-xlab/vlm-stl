"""Exercise the planner-to-RTA contract without storing a route in robot state."""

import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robot_state import Observation, Pose2D, RobotState
from rrt_planner import PlannerSettings, PlannerStatus, RRTPlanner
from rta.config import RTAConfig
from rta.rta import RTA
from rta.signal_generator import SignalGenerator


def build_planned_route():
    state = RobotState(
        current_pose=Pose2D(1.0, 1.0),
        goal_pose=Pose2D(8.0, 8.0),
        current_observation=Observation(
            timestamp=0.0, top_down_costmap=np.zeros((10, 10)),
        ),
    )
    result = RRTPlanner(PlannerSettings(seed=17)).plan_result(state)
    assert result.status is PlannerStatus.SUCCESS
    assert result.route is not None
    return state, result.route


def test_planner_trace_reaches_rta_without_route_in_state(tmp_path):
    """Verify RTA evaluates planner samples while robot state stays free of route data."""
    state, route = build_planned_route()
    rules = tmp_path / "rules.csv"
    rules.write_text("rule,input,output\nout = (dst > 5),,dst\n")
    trace = route.to_trace()
    signals = SignalGenerator(
        trace, rules, obj_hardx=8.0, obj_hardy=8.0,
    ).generate_signals()
    rta = RTA(RTAConfig(
        config_description="Direct route handoff",
        offline_mode=True, enable_logging=False, stl_rule_file=str(rules),
    ), signals)
    rta.start_offline()

    assert not {"current_route", "previous_route", "route_history"} & vars(state).keys()
    assert "current_route" not in state.snapshot()
    assert len(rta.feed.states) == len(route.waypoints)
    for sample, signal in zip(trace["trajectory_samples"], rta.feed.states):
        assert signal.time == sample["time_s"]
        assert signal.waypoint_index == sample["waypoint_index"]
        assert math.isclose(
            signal.variables["dst"],
            math.hypot(sample["x"] - 8.0, sample["y"] - 8.0),
            rel_tol=1e-6,
            abs_tol=1e-12,
        )
    failures = rta.get_failures()
    assert failures
    assert all(failure["waypoint_index"] is not None for failure in failures)


def assert_trace_rejects_invalid_sample(invalid_sample):
    _, route = build_planned_route()
    samples = route.metadata["samples"]
    if invalid_sample == "time":
        samples[1]["time"] = samples[0]["time"]
    elif invalid_sample == "geometry":
        samples[1]["x"] += 1.0
    else:
        samples[1]["time"] = float("nan")
    try:
        route.to_trace()
    except ValueError:
        return
    raise AssertionError(f"Route trace accepted an invalid {invalid_sample} sample.")


def test_trace_rejects_nonincreasing_sample_time():
    """Verify trace export rejects consecutive samples with the same timestamp."""
    assert_trace_rejects_invalid_sample("time")


def test_trace_rejects_invalid_sample_geometry():
    """Verify trace export rejects a sample whose position differs from its waypoint."""
    assert_trace_rejects_invalid_sample("geometry")


def test_trace_rejects_nonfinite_sample_time():
    """Verify trace export rejects a NaN timestamp."""
    assert_trace_rejects_invalid_sample("nonfinite")


if __name__ == "__main__":
    tmp_dir = Path(__file__).resolve().parent / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=tmp_dir) as output_dir:
        test_planner_trace_reaches_rta_without_route_in_state(Path(output_dir))
    test_trace_rejects_nonincreasing_sample_time()
    test_trace_rejects_invalid_sample_geometry()
    test_trace_rejects_nonfinite_sample_time()
    print("Route handoff tests passed.")
