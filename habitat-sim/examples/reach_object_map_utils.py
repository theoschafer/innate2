#!/usr/bin/env python3
"""
2D top-down map visualization for the reach-object task.

Provides helpers to produce a 2D map from the Habitat pathfinder and draw
goal, robot position(s), and pathfinder trajectory for debugging.
Does not depend on HabitatReachObjectEnv; only on sim/pathfinder.
"""

import argparse
import os
from typing import Any, List, Optional, Tuple, Union

import numpy as np

# Agent and navmesh: same as reach_object_env and hm3dview (30x30x30 cm, camera 20 cm, 3–35 cm scan).
CAMERA_HEIGHT_M = 0.20
AGENT_HEIGHT_M = 0.30
AGENT_RADIUS_M = 0.15
AGENT_MAX_CLIMB_M = 0.03
NAVMESH_CLEARANCE_HEIGHT_M = 0.32

# Optional: for saving images
try:
    import imageio
except ImportError:
    imageio = None

# Habitat sim only needed when building sim (e.g. in __main__ or by expert script)
def _make_sim_and_load_navmesh(
    scene: str,
    scene_dataset: Optional[str],
    navmesh_path: str,
) -> Tuple[Any, Any]:
    """Build a minimal sim (same scene + dataset as reach env) and load navmesh.
    Returns (sim, pathfinder). Caller must sim.close() when done.
    """
    import habitat_sim

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = scene
    if scene_dataset is not None:
        sim_cfg.scene_dataset_config_file = scene_dataset
    sim_cfg.enable_physics = False

    sensor_spec = habitat_sim.CameraSensorSpec()
    sensor_spec.uuid = "color_sensor"
    sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
    sensor_spec.resolution = [256, 256]
    sensor_spec.position = [0.0, CAMERA_HEIGHT_M, 0.0]

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.height = AGENT_HEIGHT_M
    agent_cfg.radius = AGENT_RADIUS_M
    agent_cfg.sensor_specifications = [sensor_spec]
    agent_cfg.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec(
            "move_forward", habitat_sim.agent.ActuationSpec(amount=0.25)
        ),
        "turn_left": habitat_sim.agent.ActionSpec(
            "turn_left", habitat_sim.agent.ActuationSpec(amount=30.0)
        ),
        "turn_right": habitat_sim.agent.ActionSpec(
            "turn_right", habitat_sim.agent.ActuationSpec(amount=30.0)
        ),
    }

    cfg = habitat_sim.Configuration(sim_cfg, [agent_cfg])
    sim = habitat_sim.Simulator(cfg)
    pathfinder = sim.pathfinder
    if not pathfinder.is_loaded and navmesh_path and os.path.isfile(navmesh_path):
        pathfinder.load_nav_mesh(navmesh_path)
    if not pathfinder.is_loaded:
        navmesh_settings = habitat_sim.NavMeshSettings()
        navmesh_settings.set_defaults()
        navmesh_settings.agent_height = NAVMESH_CLEARANCE_HEIGHT_M
        navmesh_settings.agent_radius = AGENT_RADIUS_M
        navmesh_settings.agent_max_climb = AGENT_MAX_CLIMB_M
        navmesh_settings.include_static_objects = True
        sim.recompute_navmesh(pathfinder, navmesh_settings)
    return sim, pathfinder


def get_topdown_view(
    pathfinder: Any,
    meters_per_pixel: float = 0.05,
    height: Optional[float] = None,
) -> np.ndarray:
    """Return binary top-down map (H, W). Free = True/nonzero, occupied = False/zero."""
    if not pathfinder.is_loaded:
        raise RuntimeError("Pathfinder has no navmesh loaded")
    bounds = pathfinder.get_bounds()
    if height is None:
        height = float(bounds[0][1])
    return pathfinder.get_topdown_view(meters_per_pixel, height)


def points_to_topdown(
    pathfinder: Any,
    points: List[Union[Tuple[float, float, float], np.ndarray]],
    meters_per_pixel: float,
) -> List[Tuple[int, int]]:
    """Convert 3D points (x, y, z) to 2D pixel coords (px, py) for the top-down map.
    Uses pathfinder.get_bounds() for origin. Returns list of (px, py) ints.
    """
    bounds = pathfinder.get_bounds()
    ox = float(bounds[0][0])
    oz = float(bounds[0][2])
    out = []
    for pt in points:
        if hasattr(pt, "__len__") and len(pt) >= 3:
            x, z = float(pt[0]), float(pt[2])
        else:
            x, z = float(pt[0]), float(pt[2])
        px = int((x - ox) / meters_per_pixel)
        py = int((z - oz) / meters_per_pixel)
        out.append((px, py))
    return out


def topdown_binary_to_rgb(binary_map: np.ndarray) -> np.ndarray:
    """Convert binary top-down (H, W) to RGB (H, W, 3). Free=white, occupied=black."""
    h, w = binary_map.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, :] = 255
    rgb[~binary_map] = 0
    return rgb


def draw_on_map(
    rgb: np.ndarray,
    goal_2d: Optional[Tuple[int, int]] = None,
    start_2d: Optional[Tuple[int, int]] = None,
    robot_positions_2d: Optional[List[Tuple[int, int]]] = None,
    path_points_2d: Optional[List[Tuple[int, int]]] = None,
    radius_goal: int = 8,
    radius_start: int = 12,
    radius_robot: int = 5,
    line_thickness: int = 2,
) -> np.ndarray:
    """Draw path (red), robot trajectory (blue), start (magenta), goal (green) on an RGB map.
    Start is drawn larger so it is clearly visible. Order: path, robot, start, goal."""
    h, w = rgb.shape[:2]

    def clamp(p: Tuple[int, int]) -> Tuple[int, int]:
        return (max(0, min(p[0], w - 1)), max(0, min(p[1], h - 1)))

    # 1. Geodesic path (red line)
    if path_points_2d and len(path_points_2d) >= 2:
        for i in range(len(path_points_2d) - 1):
            p0 = clamp(path_points_2d[i])
            p1 = clamp(path_points_2d[i + 1])
            x0, y0 = p0
            x1, y1 = p1
            steps = max(abs(x1 - x0), abs(y1 - y0), 1)
            for s in range(steps + 1):
                t = s / steps
                x = int(x0 + t * (x1 - x0))
                y = int(y0 + t * (y1 - y0))
                x, y = max(0, min(x, w - 1)), max(0, min(y, h - 1))
                for dx in range(-line_thickness, line_thickness + 1):
                    for dy in range(-line_thickness, line_thickness + 1):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < w and 0 <= ny < h:
                            rgb[ny, nx] = [255, 0, 0]  # red

    # 2. Robot trajectory positions (blue dots)
    if robot_positions_2d:
        for (px, py) in robot_positions_2d:
            px, py = clamp((px, py))
            for dx in range(-radius_robot, radius_robot + 1):
                for dy in range(-radius_robot, radius_robot + 1):
                    if dx * dx + dy * dy <= radius_robot * radius_robot:
                        nx, ny = px + dx, py + dy
                        if 0 <= nx < w and 0 <= ny < h:
                            rgb[ny, nx] = [0, 0, 255]  # blue

    # 3. Start position (magenta, large) so it stands out
    if start_2d is not None:
        px, py = clamp(start_2d)
        for dx in range(-radius_start, radius_start + 1):
            for dy in range(-radius_start, radius_start + 1):
                if dx * dx + dy * dy <= radius_start * radius_start:
                    nx, ny = px + dx, py + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        rgb[ny, nx] = [255, 0, 255]  # magenta

    # 4. Goal (green)
    if goal_2d is not None:
        px, py = clamp(goal_2d)
        for dx in range(-radius_goal, radius_goal + 1):
            for dy in range(-radius_goal, radius_goal + 1):
                if dx * dx + dy * dy <= radius_goal * radius_goal:
                    nx, ny = px + dx, py + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        rgb[ny, nx] = [0, 255, 0]  # green

    return rgb


def build_map_image(
    pathfinder: Any,
    meters_per_pixel: float = 0.05,
    height: Optional[float] = None,
    goal_3d: Optional[Union[Tuple[float, float, float], np.ndarray]] = None,
    start_3d: Optional[Union[Tuple[float, float, float], np.ndarray]] = None,
    robot_positions_3d: Optional[List[Union[Tuple[float, float, float], np.ndarray]]] = None,
    path_points_3d: Optional[List[Union[Tuple[float, float, float], np.ndarray]]] = None,
) -> np.ndarray:
    """Build RGB top-down map and draw path (red), robot trajectory (blue), start (magenta), goal (green).
    Use height to match the navmesh slice (e.g. start_3d[1] or goal_3d[1]) so white = navigable at that level."""
    binary = get_topdown_view(pathfinder, meters_per_pixel, height)
    rgb = topdown_binary_to_rgb(binary)

    goal_2d = None
    if goal_3d is not None:
        pts = points_to_topdown(pathfinder, [goal_3d], meters_per_pixel)
        if pts:
            goal_2d = pts[0]

    start_2d = None
    if start_3d is not None:
        pts = points_to_topdown(pathfinder, [start_3d], meters_per_pixel)
        if pts:
            start_2d = pts[0]

    robot_2d = None
    if robot_positions_3d:
        robot_2d = points_to_topdown(pathfinder, robot_positions_3d, meters_per_pixel)

    path_2d = None
    if path_points_3d:
        path_2d = points_to_topdown(pathfinder, path_points_3d, meters_per_pixel)

    draw_on_map(
        rgb,
        goal_2d=goal_2d,
        start_2d=start_2d,
        robot_positions_2d=robot_2d,
        path_points_2d=path_2d,
    )
    return rgb


# ---------------------------------------------------------------------------
# Standalone: load sim + navmesh, sample one (start, goal), find path, draw and save
# ---------------------------------------------------------------------------

def _default_scene_paths() -> Tuple[str, str, str]:
    base = "/Users/theo/Documents/innate2/habitat-data/hm3d_example"
    scene = f"{base}/hm3d-example-glb-v0.2/00337-CFVBbU9Rsyb/CFVBbU9Rsyb.glb"
    dataset = f"{base}/hm3d-example-semantic-configs-v0.2/hm3d_annotated_example_basis.scene_dataset_config.json"
    navmesh = f"{base}/hm3d-example-habitat-v0.2/00337-CFVBbU9Rsyb/CFVBbU9Rsyb.basis.navmesh"
    return scene, dataset, navmesh


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show 2D map with one path (start, goal, pathfinder path).")
    parser.add_argument("--scene", type=str, default=None, help="Path to scene GLB")
    parser.add_argument("--dataset", type=str, default=None, help="Path to scene_dataset_config.json")
    parser.add_argument("--navmesh", type=str, default=None, help="Path to .navmesh file")
    parser.add_argument("--out", type=str, default="reach_object_map.png", help="Output image path")
    parser.add_argument("--meters-per-pixel", type=float, default=0.05)
    args = parser.parse_args()

    scene, dataset, navmesh = _default_scene_paths()
    if args.scene is not None:
        scene = args.scene
    if args.dataset is not None:
        dataset = args.dataset
    if args.navmesh is not None:
        navmesh = args.navmesh

    sim, pathfinder = _make_sim_and_load_navmesh(scene, dataset, navmesh)
    try:
        if not pathfinder.is_loaded:
            print("NavMesh not loaded; cannot draw top-down map.")
            exit(1)
        pathfinder.seed(42)
        start = pathfinder.get_random_navigable_point()
        goal = pathfinder.get_random_navigable_point()
        sp = __import__("habitat_sim").ShortestPath()
        sp.requested_start = np.array(start, dtype=np.float32)
        sp.requested_end = np.array(goal, dtype=np.float32)
        found = pathfinder.find_path(sp)
        path_points = list(sp.points) if found and len(sp.points) else []
        rgb = build_map_image(
            pathfinder,
            meters_per_pixel=args.meters_per_pixel,
            height=float(start[1]),
            goal_3d=goal,
            start_3d=start,
            robot_positions_3d=[start],
            path_points_3d=path_points,
        )
        if imageio is not None:
            imageio.imwrite(args.out, rgb)
            print(f"Saved {args.out}")
        else:
            np.save(args.out.replace(".png", ".npy"), rgb)
            print(f"Saved numpy array to {args.out.replace('.png', '.npy')} (install imageio to save PNG)")
    finally:
        sim.close()
