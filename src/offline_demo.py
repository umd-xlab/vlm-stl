"""Run a one-shot route planning and RTA check on a synthetic costmap.

Run `python src/offline_demo.py` from the repository root. Use
`--output-dir` to override the default output directory, `src/output`.

The demo uses the ROS planner node to build the robot state from simulated
odometry and the synthetic costmap. It calls the node directly without
spinning it or waiting for sensor messages. For continuous planning and
velocity publishing from ROS inputs, run `src/planning_node.py`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np

from planner_config import load_planner_config
from robot_state import Observation, Pose2D, RobotState
from rrt_planner import PlannerResult, PlannerSettings, PlannerStatus, RRTPlanner
from rta.config import RTAConfig
from rta.signal_generator import SignalGenerator
from rta.rta import RTA

# rrtx.py is intentionally loaded dynamically by the planner.
from rrtx import GridCostmap


REPO_ROOT = Path(__file__).resolve().parent.parent
COSTMAP_DIR = REPO_ROOT / "sample" / "synthetic_costmaps"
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

def _run_rta(route_trace, perception, grid_costmap, obj_hardx=None, obj_hardy=None):
    config = RTAConfig.from_json(REPO_ROOT / "tests" / "config.json")
    stl_rule_file = Path(config.stl_rule_file)
    if not stl_rule_file.is_file():
        stl_rule_file = REPO_ROOT / stl_rule_file
        warnings.warn(
            f"Updating stl_rule_file from {config.stl_rule_file!r} to {str(stl_rule_file)!r}.",
            stacklevel=2,
        )
    config.stl_rule_file = str(stl_rule_file)
    if config.logging_output_folder:
        config.logging_output_folder = str(REPO_ROOT / config.logging_output_folder)
    p = SignalGenerator(route_trace, config.stl_rule_file, perception, grid_costmap, obj_hardx, obj_hardy)
    state_data = p.generate_signals()
    # state_data.to_csv("src/output/state_data.csv")
    rta = RTA(config, state_data)
    if config.offline_mode:
        rta.start_offline()
    return rta.get_failures()

def save_top_down_plot(costmap: np.ndarray, result: PlannerResult, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 7))
    image = axis.imshow(
        costmap,
        origin="lower",
        extent=(ORIGIN[0], ORIGIN[0] + costmap.shape[1] * RESOLUTION_M,
                ORIGIN[1], ORIGIN[1] + costmap.shape[0] * RESOLUTION_M),
        cmap="viridis",
        vmin=0.0,
        vmax=LETHAL_COST,
    )
    figure.colorbar(image, ax=axis, label="cost (0 traversable, 255 lethal)")
    lethal_rows, lethal_columns = np.where(costmap >= LETHAL_COST)
    axis.scatter(lethal_columns + 0.5, lethal_rows + 0.5, marker="s", color="black", label="lethal obstacle")
    axis.scatter(*START, marker="o", color="lime", edgecolors="black", label="start")
    axis.scatter(*GOAL, marker="*", s=150, color="red", edgecolors="black", label="goal")
    if result.route is not None:
        points = np.asarray(result.route.waypoints)
        axis.plot(points[:, 0], points[:, 1], color="white", linewidth=2.5, label="planned route")
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_title(f"Offline planner sanity check: {result.status.value}")
    axis.legend(loc="upper left")
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def run_demo(
    output_dir: str,
    config_path: str | Path | None = None,
) -> tuple[RobotState, PlannerResult, Path, Path]:
    """Plan one route with fallback disabled using the supplied planner config.

    Validate the route against the costmap and run the RTA checks. RTA
    violations are printed and the original route is still saved. Raise
    RuntimeError if the planner produces no route.

    Return the robot state, planner result, JSON trace path, and top-down
    PNG path. Both files are written to `output_dir`.
    """
    import rclpy
    from nav_msgs.msg import Odometry
    from planning_node import VLM_STL_Planner

    config = load_planner_config(config_path)
    planning_config = config["planning_node"]
    start = tuple(float(value) for value in planning_config["curr_loc"])
    goal = tuple(float(value) for value in planning_config["goal_loc"])
    costs = config['perception_node']['class_costs']
    costmap = get_synthetic_costmap()

    initialized_ros = not rclpy.ok()
    if initialized_ros:
        rclpy.init()

    node = None
    try:
        node = VLM_STL_Planner(config=config, offline=True)
        print(f"Running offline demo with start={start}, goal={goal}, costmap shape={costmap.shape}")
        node.perception_module.assign_test_maps(costmap, costs)

        odom = Odometry()
        odom.pose.pose.position.x = start[0]
        odom.pose.pose.position.y = start[1]
        odom.pose.pose.orientation.w = 1.0
        node.assignOdomCoords(odom) # sets the pose so the goal can be transformed
        node.goal_to_odom_pose()
        node.received_final_goal_odom = True
        node.assignOdomCoords(odom) # calculates current_to_goal_dist.
        node.create_robot_state_observation()
        robot_state = node.robot_state

        print("RobotState built successfully")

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
        result : PlannerResult = RRTPlanner(settings).plan_result(
            robot_state,
            allow_fallback=False,
            frame_id=FRAME_ID,
            position_units=POSITION_UNITS,
            time_units=TIME_UNITS,
            map_version=MAP_VERSION,
            goal_tolerance_m=GOAL_TOLERANCE_M,
        )

        MAX_REPAIRS = 1
        route_trace = None
        for _ in range(MAX_REPAIRS):
            if result.route is None:
                print("No Route to Process")
                break

            _validate_route(result, costmap)
            route_trace = result.route.to_trace()

            #TODO MAKE SURE THE COSTMAP IS UPDATED BEFORE PASSING THROUGH AGAIN
            grid = GridCostmap(costmap, origin=ORIGIN, resolution=RESOLUTION_M, lethal_cost=LETHAL_COST) #Currently recreating it every time, move to top
            # failures = _run_rta(route_trace, node.perception_module, grid, obj_hardx=10.1, obj_hardy=18.9)
            failures: list[dict] = _run_rta(route_trace, node.perception_module, grid)
            if not failures:
                print("RTA Passed")
                break

            print(failures)

            #Convert Failure Indices into map feedback
            indices = [f['waypoint_index'] for f in failures]
            failed_points = [route_trace["waypoints"][i] if i != None else 0 for i in indices]

            #TODO: Kristy it seems like the tree stuff would go here?
            #Repair Tree And Recreate Route
            #Something with RRTXPlanner.update_environment()? (from rrtx.py)
            #RRTPlanner can do a build_costmap with extra values?
    finally:
        try:
            if node is not None:
                node.destroy_node()
        finally:
            if initialized_ros and rclpy.ok():
                rclpy.shutdown()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    trace_path = output_path / "offline_demo_trace.json"
    plot_path = output_path / "offline_demo_top_down.png"
    if route_trace is None:
        raise RuntimeError("successful offline demo requires a planned route trace")
    trace_path.write_text(json.dumps(route_trace, indent=2) + "\n")
    save_top_down_plot(costmap, result, plot_path)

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
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "src" / "output"))
    args = parser.parse_args()
    run_demo(args.output_dir)


if __name__ == "__main__":
    main()
