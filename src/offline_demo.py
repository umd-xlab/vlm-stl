"""Planner-only offline sanity check on a deterministic synthetic map."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import csv
import math

import matplotlib.pyplot as plt
import numpy as np

try:
    from robot_state import Observation, Pose2D, RobotState
    from rrt_planner import PlannerResult, PlannerSettings, PlannerStatus, RRTPlanner
    from rta.config import RTAConfig
    from rta.signal_generator import SignalGenerator
    from rta.rta import RTA
except ImportError:
    from .robot_state import Observation, Pose2D, RobotState
    from .rrt_planner import PlannerResult, PlannerSettings, PlannerStatus, RRTPlanner
    from .rta.config import RTAConfig
    from .rta.signal_generator import SignalGenerator
    from .rta.rta import RTA

# rrtx.py is intentionally loaded dynamically by the planner.
import importlib.util

_rrtx_spec = importlib.util.spec_from_file_location("rrtx", Path(__file__).with_name("rrtx.py"))
if _rrtx_spec is None or _rrtx_spec.loader is None:
    raise ImportError("Unable to load rrt-x.py")
_rrtx_module = importlib.util.module_from_spec(_rrtx_spec)
sys.modules[_rrtx_spec.name] = _rrtx_module
_rrtx_spec.loader.exec_module(_rrtx_module)
GridCostmap = _rrtx_module.GridCostmap


COSTMAP_DIR = Path("sample/synthetic_costmaps")
FRAME_ID = "map"
POSITION_UNITS = "meters"
TIME_UNITS = "seconds"
MAP_VERSION = "synthetic-detour-v1"
ORIGIN = (0.0, 0.0)
RESOLUTION_M = 1.0
LETHAL_COST = 255.0
SEED = 17
START = (3.0, 5.0)
GOAL = (26.0, 25.0)
GOAL_TOLERANCE_M = 0.75



def get_synthetic_costmap(name: str = MAP_VERSION) -> np.ndarray:
    """Return a 30 m by 30 m map with a wall requiring an end detour."""
    costmap_path = COSTMAP_DIR / f"{name}.npy"
    if not costmap_path.exists():
        raise FileNotFoundError(f"Synthetic costmap not found: {costmap_path}")
    
    costmap = np.load(costmap_path)
    
    if costmap.ndim != 2:
        raise ValueError("Synthetic costmap must be a 2D array")
    return costmap


def build_demo_state() -> tuple[RobotState, np.ndarray]:
    """Build the future perception-to-planner handoff using a static map."""
    costmap = get_synthetic_costmap()
    observation = Observation(
        timestamp=0.0,
        top_down_costmap=costmap,
        class_names=["synthetic_traversable", "synthetic_obstacle"],
        metadata={"frame_id": FRAME_ID, "map_version": MAP_VERSION},
    )
    state = RobotState(
        current_pose=Pose2D(*START),
        goal_pose=Pose2D(*GOAL),
        current_observation=observation,
    )
    return state, costmap


def _validate_route(result: PlannerResult, costmap: np.ndarray) -> None:
    if result.route is None:
        return
    grid = GridCostmap(costmap, origin=ORIGIN, resolution=RESOLUTION_M, lethal_cost=LETHAL_COST)
    for point in result.route.waypoints:
        cell = grid.world_to_grid(point)
        if cell is None:
            raise ValueError(f"Route point is outside map bounds: {point}")
    for start, end in zip(result.route.waypoints[:-1], result.route.waypoints[1:]):
        if not grid.is_collision_free(start, end, resolution=0.1):
            raise ValueError(f"Route segment is not collision-free: {start} -> {end}")

def _run_rta(route_trace, perception, grid_costmap, obj_hardx=None, obj_hardy=None, log_dir=None):
    CONFIG_PATH = Path(__file__).resolve().parent.parent / "tests" / "config.json"
    config = RTAConfig.from_json(CONFIG_PATH)
    if log_dir is not None:
        config.logging_output_folder = str(log_dir)
    if not config.offline_mode:
        raise ValueError("Offline demo requires offline RTA evaluation")
    p = SignalGenerator(route_trace, config.stl_rule_file, perception, grid_costmap, obj_hardx, obj_hardy)
    state_data = p.generate_signals()
    # state_data.to_csv("src/output/state_data.csv")
    rta = RTA(config, state_data)
    if config.offline_mode:
        rta.start_offline()
    return {"failures": rta.get_failures(), "results": rta.get_robustness_results()}

class _SyntheticPerception:
    """ROS-free demo view of the configured synthetic semantic cost classes."""

    def __init__(self, costmap, prompts, costs):
        if len(prompts) != len(costs) or len(set(costs)) != len(costs):
            raise ValueError("Synthetic classes need distinct costs and matching names")
        self.prompts = list(prompts)
        self.environment = np.zeros((len(prompts) + 1, *costmap.shape))
        for index, cost in enumerate(costs, start=1):
            self.environment[index] = np.isclose(costmap, cost)
        self.environment[0] = ~np.any(self.environment[1:], axis=0)

    def get_top_down_environment_state(self):
        return self.environment


def _rule_minima(evaluation):
    minima = {}
    for item in evaluation["results"]:
        value = float(item["robustness"])
        if math.isnan(value):
            raise ValueError("RTA returned NaN robustness")
        rule = item["rule"]
        minima[rule] = min(minima.get(rule, math.inf), value)
    if not minima:
        raise ValueError("RTA produced no rule evaluations; cannot rank or approve route")
    return minima


def evaluate_and_repair(planner, initial, evaluate, *, max_repairs=1, penalty=10.0):
    """Bounded offline search. Return best evaluated candidate, never authorize motion.

    Equal-priority policy: maximize worst normalized rule robustness, then minimize
    distance. Scales are fixed from the initial rule minima, max(1, abs(rho));
    this is an explicit demo policy, not a universal measure across STL units.
    Every evaluation uses its own route-local waypoint indices and relative time.
    """
    if max_repairs < 0:
        raise ValueError("max_repairs must be nonnegative")
    candidates = []
    current = initial
    scales = None
    for attempt in range(max_repairs + 1):
        if current.route is None:
            break
        trace = current.route.to_trace()
        evaluation = evaluate(trace, attempt)
        minima = _rule_minima(evaluation)
        if scales is None:
            scales = {rule: max(1.0, abs(value)) if math.isfinite(value) else 1.0
                      for rule, value in minima.items()}
        if minima.keys() != scales.keys():
            raise ValueError("All candidates must be evaluated against the same rules")
        approved = not evaluation["failures"] and all(v >= 0 for v in minima.values())
        score = min(value / scales[rule] for rule, value in minima.items())
        record = dict(attempt=attempt, approved=approved, score=score,
                      rule_minima=minima, normalization=scales,
                      failures=evaluation["failures"], trace=trace)
        current.route.metadata["rta"] = {k: v for k, v in record.items() if k != "trace"}
        candidates.append((current, record))
        if approved or attempt == max_repairs:
            break
        if not any(f.get("waypoint_index") is not None for f in evaluation["failures"]):
            record["repair_skipped"] = "Failures have no waypoint localization"
            break
        current = planner.repair_route(current.route, evaluation["failures"], penalty=penalty)
        if current.route is None:
            record["repair_outcome"] = current.message
    if not candidates:
        raise RuntimeError("Planner produced no route to evaluate")
    selected = max(range(len(candidates)), key=lambda i: (
        candidates[i][1]["approved"], candidates[i][1]["score"],
        -candidates[i][0].route.distance()))
    return candidates[selected][0], [record for _, record in candidates], selected


def save_top_down_plot(costmap: np.ndarray, result: PlannerResult, output_path: Path, candidates=None, selected=0) -> None:
    # Reserve separate columns so the colorbar and long iteration legend never
    # cover the map. Grow vertically when displaying many repair candidates.
    height = max(7, 1.5 + 0.28 * (len(candidates or []) + 4))
    figure = plt.figure(figsize=(12, height), constrained_layout=True)
    columns = figure.add_gridspec(1, 3, width_ratios=(1, 0.04, 0.6))
    axis = figure.add_subplot(columns[0, 0])
    colorbar_axis = figure.add_subplot(columns[0, 1])
    legend_axis = figure.add_subplot(columns[0, 2])
    legend_axis.set_axis_off()
    image = axis.imshow(
        costmap,
        origin="lower",
        extent=(ORIGIN[0], ORIGIN[0] + costmap.shape[1] * RESOLUTION_M,
                ORIGIN[1], ORIGIN[1] + costmap.shape[0] * RESOLUTION_M),
        cmap="viridis",
        vmin=0.0,
        vmax=LETHAL_COST,
    )
    figure.colorbar(image, cax=colorbar_axis, label="cost (0 traversable, 255 lethal)")
    lethal_rows, lethal_columns = np.where(costmap >= LETHAL_COST)
    axis.scatter(lethal_columns + 0.5, lethal_rows + 0.5, marker="s", color="black", label="lethal obstacle")
    plot_start = result.route.waypoints[0] if result.route else START
    plot_goal = result.route.waypoints[-1] if result.route else GOAL
    axis.scatter(*plot_start, marker="o", color="lime", edgecolors="black", label="start")
    axis.scatter(*plot_goal, marker="*", s=150, color="red", edgecolors="black", label="goal")
    for record in candidates or []:
        points = np.array([(p["x"], p["y"]) for p in record["trace"]["waypoints"]])
        label = "initial" if record["attempt"] == 0 else f"repair {record['attempt']}"
        status = "approved" if record["approved"] else "violating"
        axis.plot(points[:, 0], points[:, 1], "--", linewidth=1.5,
                  label=f"{label}: {status} ({record['score']:.3g})")
    if result.route is not None:
        points = np.asarray(result.route.waypoints)
        axis.plot(points[:, 0], points[:, 1], color="white", linewidth=2.5, label=f"selected candidate {selected}")
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    assurance = ("RTA approved" if candidates[selected]["approved"] else "still violating") if candidates else "not evaluated by RTA"
    axis.set_title(f"Offline route: {result.status.value}; {assurance}")
    handles, labels = axis.get_legend_handles_labels()
    legend_axis.legend(handles, labels, loc="center left", title="Route candidates")
    figure.savefig(output_path, dpi=120, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def run_demo(
    output_dir: str | Path = "src/output",
    config_path: str | Path | None = None,
) -> tuple[RobotState, PlannerResult, Path, Path]:
    try:
        from planner_config import load_planner_config
    except ImportError:
        from .planner_config import load_planner_config

    config = load_planner_config(config_path)
    planning_config = config["planning_node"]
    start = tuple(float(value) for value in planning_config["curr_loc"])
    goal = tuple(float(value) for value in planning_config["goal_loc"])
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    costs = config['perception_node']['class_costs']
    costmap = get_synthetic_costmap()

    try:
        import rclpy
        from nav_msgs.msg import Odometry
        try:
            from planning_node import VLM_STL_Planner
        except ImportError:
            from .planning_node import VLM_STL_Planner

        if not rclpy.ok():
            rclpy.init()
        node = VLM_STL_Planner(config=config, offline=True)
        print(f"Running offline demo with start={start}, goal={goal}, costmap shape={costmap.shape}")
        try:
            node.perception_module.assign_test_maps(costmap, costs)
            perception = node.perception_module

            odom = Odometry()
            odom.pose.pose.position.x = start[0]
            odom.pose.pose.position.y = start[1]
            odom.pose.pose.orientation.w = 1.0
            node.assignOdomCoords(odom)
            node.goal_to_odom_pose()
            node.received_final_goal_odom = True
            node.assignOdomCoords(odom)
            node.create_robot_state_observation()
            robot_state = node.robot_state
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
                
        print(f"RobotState built successfully")
    except ModuleNotFoundError as error:
        if error.name != "rclpy":
            raise
        perception = _SyntheticPerception(costmap, config["perception_node"]["class_names"], costs)
        observation = Observation(
            timestamp=0.0,
            top_down_costmap=costmap,
            class_names=list(config["perception_node"]["class_names"]),
            metadata={"frame_id": FRAME_ID, "map_version": MAP_VERSION},
        )
        robot_state = RobotState(
            current_pose=Pose2D(*start),
            goal_pose=Pose2D(*goal),
            current_observation=observation,
        )

    settings = PlannerSettings(
        bounds=(0.0, 30.0, 0.0, 30.0),
        origin=ORIGIN,
        resolution=RESOLUTION_M,
        lethal_cost=LETHAL_COST,
        step_size=1.0,
        neighbor_radius=2.5,
        goal_radius=0.75,
        collision_resolution=0.1,
        max_iterations=6000,
        seed=SEED,
    )
    planner = RRTPlanner(settings)
    result = planner.plan_result(
        robot_state,
        allow_fallback=False,
        frame_id=FRAME_ID,
        position_units=POSITION_UNITS,
        time_units=TIME_UNITS,
        map_version=MAP_VERSION,
        goal_tolerance_m=GOAL_TOLERANCE_M,
    )

    grid = GridCostmap(costmap, origin=ORIGIN, resolution=RESOLUTION_M, lethal_cost=LETHAL_COST)

    def evaluate(trace, attempt):
        # Separate logs so the second evaluation does not overwrite the first.
        return _run_rta(trace, perception, grid,
                        log_dir=output_path / f"rta_candidate_{attempt}")

    _validate_route(result, costmap)
    result, candidates, selected = evaluate_and_repair(
        planner, result, evaluate, max_repairs=10, penalty=10.0)
    _validate_route(result, costmap)
    route_trace = result.route.to_trace()
    (output_path / "offline_demo_candidates.json").write_text(
        json.dumps({"selected": selected, "candidates": candidates}, indent=2) + "\n")
    print(f"Selected candidate {selected}: "
          f"{'RTA approved' if candidates[selected]['approved'] else 'still violating; offline fallback only'}")

    trace_path = output_path / "offline_demo_trace.json"
    plot_path = output_path / "offline_demo_top_down.png"
    if route_trace is None:
        raise RuntimeError("successful offline demo requires a planned route trace")
    trace_path.write_text(json.dumps(route_trace, indent=2) + "\n")
    save_top_down_plot(costmap, result, plot_path, candidates, selected)

    waypoints = route_trace["waypoints"]
    samples = route_trace["trajectory_samples"]
    print(f"RTA handoff: result.route.to_trace() -> waypoints={len(waypoints)}, samples={len(samples)}")
    print(f"planner status: {result.status.value} ({result.message})")
    print(f"RRT-X succeeded: {result.status == PlannerStatus.SUCCESS}; fallback used: {result.fallback_used}")
    print(f"start: {start}; goal: {goal}")
    print(f"goal reached: {result.goal_reached}; final goal error: {result.goal_error_m} m")
    print(f"path length: {None if result.route is None else result.route.distance()} m")
    print(f"planning time: {result.planning_time_s:.6f} s; random seed: {result.seed}")
    print(f"map origin: {result.origin}; resolution: {result.resolution_m} m/cell; lethal cost: {result.lethal_cost}")
    print(f"frame ID: {result.frame_id}; position units: {result.position_units}; time units: {result.time_units}")
    print(f"map version: {result.map_version}")
    print(f"trace artifact: {trace_path}; plot artifact: {plot_path}")
    
    return robot_state, result, trace_path, plot_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="src/output")
    args = parser.parse_args()
    run_demo(args.output_dir)


if __name__ == "__main__":
    main()
