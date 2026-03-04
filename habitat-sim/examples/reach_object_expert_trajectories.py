#!/usr/bin/env python3
"""
Generate expert trajectories for the reach-object task using the pathfinder
and GreedyGeodesicFollower. Saves (obs, goal_features, action) per step for BC.
Uses the same CFVBbU9Rsyb environment and optional precomputed navmesh.
"""

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import magnum as mn
import numpy as np

import habitat_sim
from habitat_sim.utils import common as utils
from habitat_sim.nav import GreedyGeodesicFollower

# Reuse map utils for visualization
from reach_object_map_utils import (
    _make_sim_and_load_navmesh,
    build_map_image,
)

# Goal feature convention: same as reach_object_env (normalized_dist, sin_bearing, cos_bearing)
GOAL_FEATURE_DIM = 3
MAX_DISTANCE_FOR_NORM = 15.0

# Action index: 0=move_forward, 1=turn_left, 2=turn_right, 3=stop
ACTION_NAME_TO_ID = {"move_forward": 0, "turn_left": 1, "turn_right": 2}
STOP_ACTION_ID = 3


def _get_goal_features(
    agent_state: habitat_sim.AgentState,
    goal: np.ndarray,
) -> np.ndarray:
    """Same formula as HabitatReachObjectEnv._get_goal_features."""
    pos = np.array(agent_state.position, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    dist = float(np.linalg.norm(goal - pos))
    dist_norm = min(dist / MAX_DISTANCE_FOR_NORM, 1.0)

    rot = utils.quat_to_magnum(agent_state.rotation)
    fwd = rot.transform_vector(mn.Vector3(0, 0, -1))
    fwd_2d = np.array([fwd[0], fwd[2]], dtype=np.float64)
    to_goal = goal - pos
    to_goal_2d = np.array([to_goal[0], to_goal[2]], dtype=np.float64)

    n = np.linalg.norm(to_goal_2d)
    if n < 1e-6:
        return np.array([dist_norm, 0.0, 1.0], dtype=np.float32)
    to_goal_2d = to_goal_2d / n
    fwd_len = np.linalg.norm(fwd_2d)
    if fwd_len < 1e-6:
        return np.array([dist_norm, 0.0, 1.0], dtype=np.float32)
    fwd_2d = fwd_2d / fwd_len
    cos_b = float(np.dot(fwd_2d, to_goal_2d))
    sin_b = float(fwd_2d[0] * to_goal_2d[1] - fwd_2d[1] * to_goal_2d[0])
    return np.array([dist_norm, sin_b, cos_b], dtype=np.float32)


def _action_key_to_id(key: Any) -> int:
    if key is None:
        return STOP_ACTION_ID
    if key in ACTION_NAME_TO_ID:
        return ACTION_NAME_TO_ID[key]
    return STOP_ACTION_ID


def _default_paths() -> Tuple[str, str, str]:
    base = "/Users/theo/Documents/innate2/habitat-data/hm3d_example"
    scene = f"{base}/hm3d-example-glb-v0.2/00337-CFVBbU9Rsyb/CFVBbU9Rsyb.glb"
    dataset = f"{base}/hm3d-example-semantic-configs-v0.2/hm3d_annotated_example_basis.scene_dataset_config.json"
    navmesh = f"{base}/hm3d-example-habitat-v0.2/00337-CFVBbU9Rsyb/CFVBbU9Rsyb.basis.navmesh"
    return scene, dataset, navmesh


def _ensure_navigable(pathfinder: Any, point: np.ndarray) -> Optional[np.ndarray]:
    """Snap point to navmesh and return it if navigable, else None."""
    snapped = np.array(pathfinder.snap_point(point), dtype=np.float32)
    if np.any(np.isnan(snapped)):
        return None
    if not pathfinder.is_navigable(snapped):
        return None
    return snapped


def _sample_start_in_region(
    pathfinder: Any,
    rng: np.random.RandomState,
    center: np.ndarray,
    half_extent_xz: float,
) -> Optional[np.ndarray]:
    """Sample a point in the horizontal plane: x,z in [center ± half_extent_xz], y from center; snap to navmesh, return if navigable."""
    x = center[0] + rng.uniform(-half_extent_xz, half_extent_xz)
    z = center[2] + rng.uniform(-half_extent_xz, half_extent_xz)
    y = center[1]
    raw = np.array([x, y, z], dtype=np.float32)
    return _ensure_navigable(pathfinder, raw)


def run(
    scene: str,
    scene_dataset: Optional[str],
    navmesh_path: str,
    out_dir: str,
    num_episodes: int,
    seed: int,
    min_geodesic_distance: float,
    max_steps_per_episode: int,
    save_map_every: Optional[int],
    meters_per_pixel: float,
    fixed_goal: bool = True,
    start_region_center: Optional[np.ndarray] = None,
    start_region_half_extent: float = 2.0,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.RandomState(seed)

    sim, pathfinder = _make_sim_and_load_navmesh(scene, scene_dataset, navmesh_path)
    sim.seed(seed)
    if not pathfinder.is_loaded:
        raise RuntimeError("NavMesh not loaded; provide a valid navmesh_path.")

    pathfinder.seed(seed)
    agent = sim.initialize_agent(0)
    follower = GreedyGeodesicFollower(pathfinder, agent, goal_radius=0.4)

    # Fixed goal for all episodes: sample once and ensure it is navigable
    goal: Optional[np.ndarray] = None
    map_height: Optional[float] = None  # same 2D slice for all episode maps
    if fixed_goal:
        for _ in range(500):
            raw = np.array(pathfinder.get_random_navigable_point(), dtype=np.float32)
            goal = _ensure_navigable(pathfinder, raw)
            if goal is not None:
                break
        if goal is None:
            raise RuntimeError("Could not find a valid navigable goal for fixed-goal mode.")
        map_height = float(goal[1])
        print(f"Fixed goal (navigable): {goal}")
    else:
        bounds = pathfinder.get_bounds()
        map_height = float(bounds[0][1])

    meta_list: List[Dict[str, Any]] = []

    for ep in range(num_episodes):
        # Sample start (and goal if not fixed) with minimum geodesic distance; ensure both navigable
        for _ in range(500):
            if start_region_center is not None:
                start = _sample_start_in_region(pathfinder, rng, start_region_center, start_region_half_extent)
            else:
                start_raw = np.array(pathfinder.get_random_navigable_point(), dtype=np.float32)
                start = _ensure_navigable(pathfinder, start_raw)
            if start is None:
                continue
            if not fixed_goal:
                goal_raw = np.array(pathfinder.get_random_navigable_point(), dtype=np.float32)
                goal = _ensure_navigable(pathfinder, goal_raw)
                if goal is None:
                    continue
            assert goal is not None
            sp = habitat_sim.ShortestPath()
            sp.requested_start = start
            sp.requested_end = goal
            found = pathfinder.find_path(sp)
            if not found or (sp.geodesic_distance is not None and sp.geodesic_distance < min_geodesic_distance):
                continue
            # Ensure path stays on navmesh (points should be navigable)
            break
        else:
            print(f"Episode {ep}: could not find valid start (and goal) with min distance {min_geodesic_distance}, skipping.")
            continue

        # Set agent at start with fixed yaw 0 (facing -Z in Habitat)
        agent_state = habitat_sim.AgentState()
        agent_state.position = start
        agent_state.rotation = utils.quat_from_magnum(
            mn.Quaternion.rotation(-mn.Rad(0.0), mn.Vector3(0, 1.0, 0))
        )
        agent.set_state(agent_state)
        # Ensure sim has applied state before follower plans (some backends apply on next step)
        sim.get_sensor_observations()
        actual = agent.get_state()
        if np.linalg.norm(np.array(actual.position) - start) > 1e-4:
            agent.set_state(agent_state)

        # Get expert action sequence (list of keys ending with None)
        try:
            action_keys = follower.find_path(goal)
        except Exception:
            print(f"Episode {ep}: GreedyGeodesicFollower failed, skipping.")
            continue

        if not action_keys:
            continue
        steps_to_execute = list(action_keys)

        obs_list: List[np.ndarray] = []
        goal_features_list: List[np.ndarray] = []
        action_ids_list: List[int] = []
        positions_list: List[np.ndarray] = []

        for step_idx, action_key in enumerate(steps_to_execute):
            if step_idx >= max_steps_per_episode:
                break
            state = agent.get_state()
            obs = sim.get_sensor_observations()["color_sensor"]
            if obs.shape[-1] > 3:
                obs = obs[..., :3].copy()
            goal_f = _get_goal_features(state, goal)
            action_id = _action_key_to_id(action_key)
            obs_list.append(obs)
            goal_features_list.append(goal_f)
            action_ids_list.append(action_id)
            positions_list.append(np.array(state.position, dtype=np.float32))
            if action_key is None:
                break
            sim.step(action_key)

        if not obs_list:
            continue

        # Save episode: one npz per episode
        obs_stack = np.stack(obs_list, axis=0)
        goal_features_stack = np.stack(goal_features_list, axis=0)
        action_ids_arr = np.array(action_ids_list, dtype=np.int64)
        positions_stack = np.stack(positions_list, axis=0)

        ep_file = os.path.join(out_dir, f"episode_{ep:06d}.npz")
        np.savez_compressed(
            ep_file,
            obs=obs_stack,
            goal_features=goal_features_stack,
            actions=action_ids_arr,
            positions=positions_stack,
            start=start,
            goal=goal,
        )
        meta_list.append({
            "episode": ep,
            "file": os.path.basename(ep_file),
            "length": len(obs_list),
            "start": start.tolist(),
            "goal": goal.tolist(),
        })

        # Optional: save 2D map image (fixed height so all episodes show the same map)
        if save_map_every is not None and (ep % save_map_every == 0) and map_height is not None:
            path_points = list(sp.points) if found and sp.points else []
            img = build_map_image(
                pathfinder,
                meters_per_pixel=meters_per_pixel,
                height=map_height,
                goal_3d=goal,
                start_3d=start,
                robot_positions_3d=positions_list,
                path_points_3d=path_points,
            )
            try:
                import imageio
                imageio.imwrite(os.path.join(out_dir, f"map_ep_{ep:06d}.png"), img)
            except Exception:
                pass

        if (ep + 1) % 10 == 0:
            print(f"Generated {ep + 1}/{num_episodes} episodes.")

    sim.close()

    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"num_episodes": len(meta_list), "episodes": meta_list}, f, indent=2)
    print(f"Done. Saved {len(meta_list)} episodes to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    scene, dataset, navmesh = _default_paths()
    parser.add_argument("--scene", type=str, default=scene)
    parser.add_argument("--dataset", type=str, default=dataset)
    parser.add_argument("--navmesh", type=str, default=navmesh)
    parser.add_argument("--out-dir", type=str, default="./expert_trajectories")
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--min-geodesic-distance", type=float, default=1.5)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--save-map-every", type=int, default=None, help="Save 2D map every N episodes")
    parser.add_argument("--meters-per-pixel", type=float, default=0.05)
    parser.add_argument("--no-fixed-goal", action="store_true", help="Sample a new goal each episode (default: one fixed goal for all)")
    parser.add_argument(
        "--start-region-center",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="If set, sample start positions only in a horizontal patch: center (X,Y,Z) with ±half-extent in x and z (y from center, then snap to floor). E.g. 8 -3 -3.",
    )
    parser.add_argument(
        "--start-region-half-extent",
        type=float,
        default=2.0,
        help="Half-extent (m) for start region in x and z (horizontal plane) when --start-region-center is set (default 2).",
    )
    args = parser.parse_args()

    start_center = None
    if args.start_region_center is not None:
        start_center = np.array(args.start_region_center, dtype=np.float32)
        print(f"Start region (horizontal): center {start_center}, ±{args.start_region_half_extent} in x and z")

    run(
        scene=args.scene,
        scene_dataset=args.dataset,
        navmesh_path=args.navmesh,
        out_dir=args.out_dir,
        num_episodes=args.num_episodes,
        seed=args.seed,
        min_geodesic_distance=args.min_geodesic_distance,
        max_steps_per_episode=args.max_steps,
        save_map_every=args.save_map_every,
        meters_per_pixel=args.meters_per_pixel,
        fixed_goal=not args.no_fixed_goal,
        start_region_center=start_center,
        start_region_half_extent=args.start_region_half_extent,
    )


if __name__ == "__main__":
    main()
