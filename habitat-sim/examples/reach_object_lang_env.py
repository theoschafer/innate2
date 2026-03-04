#!/usr/bin/env python3
"""
Multi-scene language-conditioned reach-object environment.

Uses object_locations.txt (parsed via reach_object_object_locations): each episode
is (scene, object) with start/goal from file and instruction string (e.g. "go to the elliptic bike").
"""

import math
import os
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import magnum as mn
import numpy as np

import habitat_sim
from habitat_sim.utils import common as utils

from reach_object_object_locations import (
    EnvSpec,
    load_object_locations,
)
from reach_object_env import (
    AGENT_HEIGHT_M,
    AGENT_RADIUS_M,
    CAMERA_HEIGHT_M,
    NAVMESH_CLEARANCE_HEIGHT_M,
)


@dataclass
class LangEnvConfig:
    """Config for the language-conditioned env; reuses agent/navmesh params from reach_object_env."""
    width: int = 256
    height: int = 256
    seed: int = 1
    success_radius: float = 0.4
    max_steps: int = 300
    step_penalty: float = -0.005
    collision_penalty: float = -0.1
    success_reward: float = 1.0
    distance_reward_scale: float = 0.2
    default_scene_dataset: Optional[str] = None


# Default dataset config for HM3D (used when EnvSpec.scene_dataset is None)
DEFAULT_SCENE_DATASET = (
    "/Users/theo/Documents/innate2/habitat-data/hm3d_example/"
    "hm3d-example-semantic-configs-v0.2/hm3d_annotated_example_basis.scene_dataset_config.json"
)


class HabitatReachObjectLangEnv:
    """
    Multi-scene, language-conditioned point-goal env.
    reset() returns obs and info with "instruction"; goal and start come from object_locations.
    """

    GOAL_FEATURE_DIM = 3
    _MAX_DISTANCE_FOR_NORM = 15.0

    def __init__(
        self,
        env_specs: List[EnvSpec],
        cfg: Optional[LangEnvConfig] = None,
        default_scene_dataset: Optional[str] = None,
    ) -> None:
        self._env_specs = env_specs
        self.cfg = cfg or LangEnvConfig()
        self._dataset = default_scene_dataset or self.cfg.default_scene_dataset or DEFAULT_SCENE_DATASET
        self._rng = np.random.RandomState(self.cfg.seed)

        self._current_env_index: Optional[int] = None
        self._current_object_index: Optional[int] = None
        self._current_instruction: str = ""
        self._sim: Optional[habitat_sim.Simulator] = None
        self._agent: Optional[Any] = None
        self._pathfinder_available = False
        self._action_names = ["move_forward", "turn_left", "turn_right"]
        self._current_goal: Optional[np.ndarray] = None
        self._prev_dist: Optional[float] = None
        self._step_count = 0

    @property
    def observation_shape(self) -> Tuple[int, int, int]:
        return (self.cfg.height, self.cfg.width, 3)

    @property
    def num_actions(self) -> int:
        return len(self._action_names)

    def _make_sim(self, scene_glb: str, scene_dataset: Optional[str]) -> habitat_sim.Simulator:
        sim_cfg = habitat_sim.SimulatorConfiguration()
        sim_cfg.scene_id = scene_glb
        if scene_dataset is not None:
            sim_cfg.scene_dataset_config_file = scene_dataset
        sim_cfg.enable_physics = False
        sim_cfg.gpu_device_id = 0

        sensor_spec = habitat_sim.CameraSensorSpec()
        sensor_spec.uuid = "color_sensor"
        sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
        sensor_spec.resolution = [self.cfg.height, self.cfg.width]
        sensor_spec.position = [0.0, CAMERA_HEIGHT_M, 0.0]
        sensor_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE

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
        try:
            sim = habitat_sim.Simulator(cfg)
        except RuntimeError:
            habitat_sim.Simulator.close_all()
            sim = habitat_sim.Simulator(cfg)
        sim.seed(self.cfg.seed)
        return sim

    def _ensure_pathfinder(self) -> bool:
        if self._sim is None or self._sim.pathfinder.is_loaded:
            if self._sim is not None:
                return True
            return False
        try:
            navmesh_settings = habitat_sim.NavMeshSettings()
            navmesh_settings.set_defaults()
            navmesh_settings.agent_height = NAVMESH_CLEARANCE_HEIGHT_M
            navmesh_settings.agent_radius = AGENT_RADIUS_M
            navmesh_settings.include_static_objects = True
            success = self._sim.recompute_navmesh(
                self._sim.pathfinder,
                navmesh_settings,
            )
            return success and self._sim.pathfinder.is_loaded
        except Exception:
            return False

    def _switch_scene(self, env_index: int) -> None:
        if self._sim is not None:
            self._sim.close()
            self._sim = None
        spec = self._env_specs[env_index]
        scene_dataset = spec.scene_dataset or self._dataset
        self._sim = self._make_sim(spec.glb_path, scene_dataset)
        self._agent = self._sim.initialize_agent(0)
        self._pathfinder_available = self._ensure_pathfinder()
        self._current_env_index = env_index

    def _distance_to_goal(self) -> float:
        if self._current_goal is None or self._agent is None:
            return 0.0
        return float(np.linalg.norm(np.array(self._agent.get_state().position) - self._current_goal))

    def _get_goal_features(self) -> np.ndarray:
        if self._current_goal is None or self._agent is None:
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        agent_state = self._agent.get_state()
        pos = np.array(agent_state.position, dtype=np.float64)
        goal = np.array(self._current_goal, dtype=np.float64)
        dist = float(np.linalg.norm(goal - pos))
        dist_norm = min(dist / self._MAX_DISTANCE_FOR_NORM, 1.0)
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

    def _detect_collision(self, prev_state: habitat_sim.AgentState, action_name: str) -> bool:
        if not self._pathfinder_available or action_name != "move_forward" or self._sim is None:
            return False
        amount = 0.25
        forward_local = np.array([0.0, 0.0, -amount], dtype=np.float32)
        prev_rot = utils.quat_to_magnum(prev_state.rotation)
        forward_world = prev_rot.transform_vector(mn.Vector3(*forward_local))
        intended_translation = prev_state.position + np.array(
            [forward_world[0], forward_world[1], forward_world[2]], dtype=np.float32
        )
        start = prev_state.position
        end = self._sim.step_filter(start, intended_translation)
        before = float(np.dot(intended_translation - start, intended_translation - start))
        after = float(np.dot(end - start, end - start))
        return (after + 1e-5) < before

    def reset(
        self,
        env_index: Optional[int] = None,
        object_index: Optional[int] = None,
    ) -> Tuple[np.ndarray, dict]:
        if env_index is None or object_index is None:
            env_index = int(self._rng.randint(len(self._env_specs)))
            spec = self._env_specs[env_index]
            object_index = int(self._rng.randint(len(spec.objects)))

        if self._current_env_index != env_index:
            self._switch_scene(env_index)

        spec = self._env_specs[env_index]
        obj = spec.objects[object_index]
        self._current_object_index = object_index
        self._current_instruction = obj.instruction
        self._current_goal = np.array(obj.goal_position, dtype=np.float32)

        if self._pathfinder_available:
            snapped_goal = np.array(self._sim.pathfinder.snap_point(self._current_goal), dtype=np.float32)
            if not np.any(np.isnan(snapped_goal)):
                self._current_goal = snapped_goal
            start_pos = np.array(obj.start_position, dtype=np.float32)
            snapped_start = np.array(self._sim.pathfinder.snap_point(start_pos), dtype=np.float32)
            if not np.any(np.isnan(snapped_start)) and self._sim.pathfinder.is_navigable(snapped_start):
                start_pos = snapped_start
        else:
            start_pos = np.array(obj.start_position, dtype=np.float32)

        agent_state = habitat_sim.AgentState()
        agent_state.position = start_pos
        yaw = self._rng.uniform(0.0, 2.0 * math.pi)
        agent_state.rotation = utils.quat_from_magnum(
            mn.Quaternion.rotation(-mn.Rad(yaw), mn.Vector3(0, 1.0, 0))
        )
        self._agent.set_state(agent_state)

        self._step_count = 0
        self._prev_dist = self._distance_to_goal()

        obs = self._sim.get_sensor_observations()["color_sensor"]
        info = {
            "instruction": self._current_instruction,
            "distance_to_goal": self._prev_dist,
            "goal_features": self._get_goal_features(),
            "position": np.array(self._agent.get_state().position, dtype=np.float32),
            "step_count": 0,
            "success": False,
            "collided": False,
            "env_index": env_index,
            "object_index": object_index,
        }
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        if action < 0 or action >= self.num_actions:
            raise ValueError(f"Invalid action index {action}")
        action_name = self._action_names[action]
        prev_state = self._agent.get_state()
        prev_dist = self._prev_dist if self._prev_dist is not None else self._distance_to_goal()
        collided = self._detect_collision(prev_state, action_name)
        self._sim.step(action_name)
        self._step_count += 1
        obs = self._sim.get_sensor_observations()["color_sensor"]
        dist = self._distance_to_goal()
        self._prev_dist = dist
        reward = self.cfg.distance_reward_scale * (prev_dist - dist) + self.cfg.step_penalty
        if collided:
            reward += self.cfg.collision_penalty
        done = False
        success = dist < self.cfg.success_radius
        if success:
            reward += self.cfg.success_reward
            done = True
        if self._step_count >= self.cfg.max_steps:
            done = True
        info = {
            "instruction": self._current_instruction,
            "distance_to_goal": dist,
            "collided": collided,
            "success": success,
            "step_count": self._step_count,
            "goal_features": self._get_goal_features(),
            "position": np.array(self._agent.get_state().position, dtype=np.float32),
        }
        return obs, reward, done, info

    def close(self) -> None:
        if self._sim is not None:
            self._sim.close()
            self._sim = None
        self._current_env_index = None


def make_lang_env(
    object_locations_path: str,
    default_scene_dataset: Optional[str] = None,
    cfg: Optional[LangEnvConfig] = None,
) -> HabitatReachObjectLangEnv:
    env_specs = load_object_locations(object_locations_path)
    return HabitatReachObjectLangEnv(
        env_specs=env_specs,
        cfg=cfg,
        default_scene_dataset=default_scene_dataset,
    )
