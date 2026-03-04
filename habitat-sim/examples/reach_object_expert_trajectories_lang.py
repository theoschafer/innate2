#!/usr/bin/env python3
"""
Generate expert trajectories for language-conditioned navigation.
For each (scene, object) from object_locations.txt: run GreedyGeodesicFollower from
start to goal, record (obs, instruction, action). Saves npz per episode for BC-VLM.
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

from reach_object_object_locations import load_object_locations, EnvSpec
from reach_object_map_utils import _make_sim_and_load_navmesh

# Action index: 0=move_forward, 1=turn_left, 2=turn_right, 3=stop
ACTION_NAME_TO_ID = {"move_forward": 0, "turn_left": 1, "turn_right": 2}
STOP_ACTION_ID = 3


def _action_key_to_id(key: Any) -> int:
    if key is None:
        return STOP_ACTION_ID
    return ACTION_NAME_TO_ID.get(key, STOP_ACTION_ID)


def run_one_episode(
    sim: habitat_sim.Simulator,
    pathfinder: Any,
    agent: Any,
    start: np.ndarray,
    goal: np.ndarray,
    instruction: str,
    max_steps: int,
) -> Tuple[List[np.ndarray], List[int], Optional[np.ndarray]]:
    """
    Run follower from start to goal; return (obs_list, action_ids_list, positions_stack).
    Returns empty lists if follower fails.
    """
    agent_state = habitat_sim.AgentState()
    agent_state.position = start
    agent_state.rotation = utils.quat_from_magnum(
        mn.Quaternion.rotation(-mn.Rad(0.0), mn.Vector3(0, 1.0, 0))
    )
    agent.set_state(agent_state)
    sim.get_sensor_observations()

    follower = GreedyGeodesicFollower(pathfinder, agent, goal_radius=0.4)
    try:
        action_keys = follower.find_path(goal)
    except Exception:
        return [], [], None
    if not action_keys:
        return [], [], None

    obs_list: List[np.ndarray] = []
    action_ids_list: List[int] = []
    positions_list: List[np.ndarray] = []

    for step_idx, action_key in enumerate(list(action_keys)):
        if step_idx >= max_steps:
            break
        state = agent.get_state()
        obs = sim.get_sensor_observations()["color_sensor"]
        if obs.shape[-1] > 3:
            obs = obs[..., :3].copy()
        obs_list.append(obs)
        action_ids_list.append(_action_key_to_id(action_key))
        positions_list.append(np.array(state.position, dtype=np.float32))
        if action_key is None:
            break
        sim.step(action_key)

    if not obs_list:
        return [], [], None
    positions_stack = np.stack(positions_list, axis=0)
    return obs_list, action_ids_list, positions_stack


def run(
    object_locations_path: str,
    out_dir: str,
    default_scene_dataset: Optional[str],
    max_steps_per_episode: int,
    seed: int,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    env_specs = load_object_locations(object_locations_path)
    dataset = default_scene_dataset or (
        "/Users/theo/Documents/innate2/habitat-data/hm3d_example/"
        "hm3d-example-semantic-configs-v0.2/hm3d_annotated_example_basis.scene_dataset_config.json"
    )
    meta_list: List[Dict[str, Any]] = []
    episode_count = 0

    for env_index, spec in enumerate(env_specs):
        scene_glb = spec.glb_path
        scene_dataset = spec.scene_dataset or dataset
        navmesh_path = ""  # force recompute
        sim, pathfinder = _make_sim_and_load_navmesh(scene_glb, scene_dataset, navmesh_path)
        if not pathfinder.is_loaded:
            print(f"Env {env_index}: NavMesh not loaded, skipping.")
            sim.close()
            continue
        agent = sim.initialize_agent(0)

        for obj_index, obj in enumerate(spec.objects):
            start = np.array(obj.start_position, dtype=np.float32)
            goal = np.array(obj.goal_position, dtype=np.float32)
            start = np.array(pathfinder.snap_point(start), dtype=np.float32)
            goal = np.array(pathfinder.snap_point(goal), dtype=np.float32)
            if np.any(np.isnan(start)) or np.any(np.isnan(goal)):
                print(f"  Object {obj_index} ({obj.instruction}): snap failed, skip.")
                continue
            if not pathfinder.is_navigable(start) or not pathfinder.is_navigable(goal):
                print(f"  Object {obj_index} ({obj.instruction}): not navigable, skip.")
                continue

            obs_list, action_ids_list, positions_stack = run_one_episode(
                sim, pathfinder, agent, start, goal, obj.instruction, max_steps_per_episode
            )
            if not obs_list:
                print(f"  Object {obj_index} ({obj.instruction}): no trajectory, skip.")
                continue

            obs_stack = np.stack(obs_list, axis=0)
            action_ids_arr = np.array(action_ids_list, dtype=np.int64)
            ep_file = os.path.join(out_dir, f"episode_{episode_count:06d}.npz")
            np.savez_compressed(
                ep_file,
                obs=obs_stack,
                instruction=obj.instruction,
                actions=action_ids_arr,
                positions=positions_stack,
                start=start,
                goal=goal,
                env_index=env_index,
                object_index=obj_index,
            )
            meta_list.append({
                "episode": episode_count,
                "file": os.path.basename(ep_file),
                "length": len(obs_list),
                "env_index": env_index,
                "object_index": obj_index,
                "instruction": obj.instruction,
            })
            episode_count += 1
            print(f"  Saved {obj.instruction} -> {ep_file}")

        sim.close()

    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"num_episodes": episode_count, "episodes": meta_list}, f, indent=2)
    print(f"Done. Saved {episode_count} episodes to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate expert trajectories with instructions for BC-VLM.")
    parser.add_argument("--object-locations", type=str, required=True, help="Path to object_locations.txt")
    parser.add_argument("--out-dir", type=str, default="./expert_trajectories_lang")
    parser.add_argument("--dataset", type=str, default=None, help="Scene dataset config (default: HM3D example)")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run(
        object_locations_path=args.object_locations,
        out_dir=args.out_dir,
        default_scene_dataset=args.dataset,
        max_steps_per_episode=args.max_steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
