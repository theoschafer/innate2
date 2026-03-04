#!/usr/bin/env python3

import math
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import magnum as mn
import numpy as np

import habitat_sim
from habitat_sim.utils import common as utils


# Fixed goal position (x, y, z) and start region half-extent (m) in horizontal plane.
FIXED_GOAL_POSITION: Tuple[float, float, float] = (7.558224, -2.5664654, -3.0596972)
START_REGION_HALF_EXTENT: float = 1.5

# Agent and navmesh: 30x30x30 cm agent, camera at 20 cm, can step over 3 cm; navigable = free between 3–35 cm.
CAMERA_HEIGHT_M = 0.20
AGENT_HEIGHT_M = 0.30
AGENT_RADIUS_M = 0.15
AGENT_MAX_CLIMB_M = 0.03
NAVMESH_CLEARANCE_HEIGHT_M = 0.32   # 35 - 3 cm for navigability scan


@dataclass
class ReachObjectEnvConfig:
    scene: str
    scene_dataset: Optional[str]
    width: int = 256
    height: int = 256
    sensor_height: float = 0.2   # camera height (m); matches CAMERA_HEIGHT_M
    seed: int = 1
    enable_physics: bool = False
    success_radius: float = 0.4
    min_start_distance: float = 1.0
    max_steps: int = 300
    step_penalty: float = -0.005
    collision_penalty: float = -0.1
    success_reward: float = 1.0
    distance_reward_scale: float = 0.2
    # If set, goal is always this position (snapped to navmesh). Start is then sampled in horizontal patch around it.
    fixed_goal_position: Optional[Tuple[float, float, float]] = None
    start_region_half_extent: Optional[float] = None


class HabitatReachObjectEnv:
    """
    Minimal Gym-style environment wrapper around Habitat-Sim for
    a point-goal reaching task without semantics.

    Observations: RGB uint8 array from the agent's forward camera.
    Actions: discrete {0: move_forward, 1: turn_left, 2: turn_right}.
    Episodes end on success (reach goal) or max_steps only.
    """

    def __init__(
        self,
        cfg: ReachObjectEnvConfig,
        goal_pos_candidates: Optional[List[np.ndarray]] = None,
    ) -> None:
        self.cfg = cfg
        self._goal_pos_candidates = (
            [np.array(g, dtype=np.float32) for g in (goal_pos_candidates or [])]
        )
        if self.cfg.fixed_goal_position is None and not self._goal_pos_candidates:
            raise ValueError("Provide goal_pos_candidates or set config fixed_goal_position.")

        self._sim = self._make_sim()
        self._rng = np.random.RandomState(cfg.seed)

        self._agent_id = 0
        self._agent = self._sim.initialize_agent(self._agent_id)

        # Ensure pathfinder/navmesh is available (required for snap_point and get_random_navigable_point).
        # When loading a raw .glb (e.g. HM3D) no navmesh is bundled, so we recompute at runtime.
        self._pathfinder_available = self._ensure_pathfinder()

        # Action mapping: int -> Habitat action name (no "stop" to avoid early termination)
        self._action_names = ["move_forward", "turn_left", "turn_right"]

        self._current_goal: Optional[np.ndarray] = None
        self._prev_dist: Optional[float] = None
        self._step_count: int = 0

    def _make_sim(self) -> habitat_sim.Simulator:
        sim_cfg = habitat_sim.SimulatorConfiguration()
        sim_cfg.scene_id = self.cfg.scene
        if self.cfg.scene_dataset is not None:
            sim_cfg.scene_dataset_config_file = self.cfg.scene_dataset
        sim_cfg.enable_physics = self.cfg.enable_physics
        sim_cfg.gpu_device_id = 0

        # Camera sensor
        sensor_spec = habitat_sim.CameraSensorSpec()
        sensor_spec.uuid = "color_sensor"
        sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
        sensor_spec.resolution = [self.cfg.height, self.cfg.width]
        sensor_spec.position = [0.0, self.cfg.sensor_height, 0.0]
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
            # In case there was a previous simulator, close it and retry.
            habitat_sim.Simulator.close_all()
            sim = habitat_sim.Simulator(cfg)

        sim.seed(self.cfg.seed)
        return sim

    def _ensure_pathfinder(self) -> bool:
        """Ensure a navmesh is loaded so pathfinder APIs are safe. Uses 3–35 cm clearance, 3 cm max climb."""
        if self._sim.pathfinder.is_loaded:
            return True
        try:
            navmesh_settings = habitat_sim.NavMeshSettings()
            navmesh_settings.set_defaults()
            navmesh_settings.agent_height = NAVMESH_CLEARANCE_HEIGHT_M
            navmesh_settings.agent_radius = AGENT_RADIUS_M
            navmesh_settings.agent_max_climb = AGENT_MAX_CLIMB_M
            navmesh_settings.include_static_objects = True
            success = self._sim.recompute_navmesh(
                self._sim.pathfinder,
                navmesh_settings,
            )
            return success and self._sim.pathfinder.is_loaded
        except Exception:
            return False

    @property
    def observation_shape(self) -> Tuple[int, int, int]:
        return (self.cfg.height, self.cfg.width, 3)

    @property
    def num_actions(self) -> int:
        return len(self._action_names)

    def _sample_goal(self) -> np.ndarray:
        if self.cfg.fixed_goal_position is not None:
            raw_goal = np.array(self.cfg.fixed_goal_position, dtype=np.float32)
            if not self._pathfinder_available:
                return raw_goal
            snapped = np.array(self._sim.pathfinder.snap_point(raw_goal), dtype=np.float32)
            if np.isnan(np.sum(snapped)):
                return raw_goal
            return snapped
        idx = int(self._rng.randint(len(self._goal_pos_candidates)))
        raw_goal = self._goal_pos_candidates[idx].astype(np.float32)
        if not self._pathfinder_available:
            return np.array(raw_goal, dtype=np.float32)
        snapped = np.array(self._sim.pathfinder.snap_point(raw_goal), dtype=np.float32)
        if np.isnan(np.sum(snapped)):
            return raw_goal
        return snapped

    def _sample_start(self, goal: np.ndarray) -> np.ndarray:
        if not self._pathfinder_available:
            offset = np.array([self.cfg.min_start_distance, 0.0, 0.0], dtype=np.float32)
            return np.array(goal + offset, dtype=np.float32)
        h = self.cfg.start_region_half_extent
        if h is not None:
            # Sample in horizontal patch: x,z in [goal ± h], same height as goal (y).
            for _ in range(100):
                x = goal[0] + self._rng.uniform(-h, h)
                z = goal[2] + self._rng.uniform(-h, h)
                y = goal[1]
                raw = np.array([x, y, z], dtype=np.float32)
                snapped = np.array(self._sim.pathfinder.snap_point(raw), dtype=np.float32)
                if np.any(np.isnan(snapped)) or not self._sim.pathfinder.is_navigable(snapped):
                    continue
                if np.linalg.norm(snapped - goal) >= self.cfg.min_start_distance:
                    return snapped
            # Fallback: one more try with random navigable point in full map
        for _ in range(100):
            start = self._sim.pathfinder.get_random_navigable_point()
            if np.linalg.norm(np.array(start) - goal) >= self.cfg.min_start_distance:
                return np.array(start, dtype=np.float32)
        return np.array(self._sim.pathfinder.get_random_navigable_point(), dtype=np.float32)

    def reset(self) -> np.ndarray:
        # Reset sim and agent state
        self._sim.reset()
        self._agent = self._sim.initialize_agent(self._agent_id)

        self._current_goal = self._sample_goal()
        start = self._sample_start(self._current_goal)

        agent_state = habitat_sim.AgentState()
        agent_state.position = start

        # Random yaw orientation
        yaw = self._rng.uniform(0.0, 2.0 * math.pi)
        agent_state.rotation = utils.quat_from_magnum(
            mn.Quaternion.rotation(-mn.Rad(yaw), mn.Vector3(0, 1.0, 0))
        )
        self._agent.set_state(agent_state)

        self._step_count = 0
        self._prev_dist = self._distance_to_goal()

        obs = self._sim.get_sensor_observations()["color_sensor"]
        info = {
            "distance_to_goal": self._prev_dist,
            "goal_features": self._get_goal_features(),
            "position": np.array(self._agent.get_state().position, dtype=np.float32),
            "step_count": 0,
            "success": False,
            "collided": False,
        }
        return obs, info

    def _distance_to_goal(self) -> float:
        assert self._current_goal is not None
        agent_state = self._agent.get_state()
        return float(np.linalg.norm(agent_state.position - self._current_goal))

    # Goal feature dimension: [normalized_dist, sin(bearing), cos(bearing)]
    GOAL_FEATURE_DIM = 3
    _MAX_DISTANCE_FOR_NORM = 15.0

    def _get_goal_features(self) -> np.ndarray:
        """Return (GOAL_FEATURE_DIM,) array: normalized distance, sin(bearing), cos(bearing)."""
        assert self._current_goal is not None
        agent_state = self._agent.get_state()
        pos = np.array(agent_state.position, dtype=np.float64)
        goal = np.array(self._current_goal, dtype=np.float64)
        dist = float(np.linalg.norm(goal - pos))
        dist_norm = min(dist / self._MAX_DISTANCE_FOR_NORM, 1.0)

        # Agent forward in world (Habitat: -Z is forward)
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
        # Bearing: angle from forward to to_goal in horizontal plane
        cos_b = float(np.dot(fwd_2d, to_goal_2d))
        sin_b = float(fwd_2d[0] * to_goal_2d[1] - fwd_2d[1] * to_goal_2d[0])
        return np.array([dist_norm, sin_b, cos_b], dtype=np.float32)

    def _detect_collision(
        self, prev_state: habitat_sim.AgentState, action_name: str
    ) -> bool:
        """
        Approximate collision detection by comparing distance moved
        before and after applying navmesh-based step filtering.
        Only used for the move_forward action.
        """
        if not self._pathfinder_available or action_name != "move_forward":
            return False

        # Build a prospective rigid state by manually applying the forward motion.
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
        eps = 1e-5
        return (after + eps) < before

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, dict]:
        if action < 0 or action >= self.num_actions:
            raise ValueError(f"Invalid action index {action}")

        action_name = self._action_names[action]

        prev_state = self._agent.get_state()
        prev_dist = self._prev_dist if self._prev_dist is not None else self._distance_to_goal()

        collided = self._detect_collision(prev_state, action_name)

        # Apply discrete Habitat action
        self._sim.step(action_name)

        self._step_count += 1

        # New observation and distance
        obs = self._sim.get_sensor_observations()["color_sensor"]
        dist = self._distance_to_goal()
        self._prev_dist = dist

        # Reward shaping: distance progress
        reward = 0.0
        delta = prev_dist - dist
        reward += self.cfg.distance_reward_scale * delta

        # Step penalty
        reward += self.cfg.step_penalty

        # Collision penalty
        if collided:
            reward += self.cfg.collision_penalty

        # Success and termination: only count as success when actually at the goal
        done = False
        success = dist < self.cfg.success_radius
        if success:
            reward += self.cfg.success_reward
            done = True

        if self._step_count >= self.cfg.max_steps:
            done = True

        info = {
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


def make_default_reach_env(
    data_path: str,
    goal_pos_candidates: Optional[List[np.ndarray]] = None,
) -> HabitatReachObjectEnv:
    """
    Helper that constructs a default environment using the ReplicaCAD
    quickstart stage and a simple set of hard-coded goal positions.
    """
    # ReplicaCAD quickstart scene and dataset used in the tutorial.
    scene = (
        "/Users/theo/Documents/innate2/habitat-data/hm3d_example/"
        "hm3d-example-glb-v0.2/00337-CFVBbU9Rsyb/CFVBbU9Rsyb.glb"
    )
    scene_dataset = (
        "/Users/theo/Documents/innate2/habitat-data/hm3d_example/"
        "hm3d-example-semantic-configs-v0.2/"
        "hm3d_annotated_example_basis.scene_dataset_config.json"
    )

    cfg = ReachObjectEnvConfig(
        scene=scene,
        scene_dataset=scene_dataset,
        fixed_goal_position=FIXED_GOAL_POSITION,
        start_region_half_extent=START_REGION_HALF_EXTENT,
    )

    # goal_pos_candidates ignored when fixed_goal_position is set; pass empty or override for other goals.
    if goal_pos_candidates is None:
        goal_pos_candidates = []

    return HabitatReachObjectEnv(cfg=cfg, goal_pos_candidates=goal_pos_candidates)


if __name__ == "__main__":
    # Simple smoke test that runs a few random steps.
    import git

    repo = git.Repo(".", search_parent_directories=True)
    root = repo.working_tree_dir
    data_path = os.path.join(root, "data")

    env = make_default_reach_env(data_path=data_path)
    obs, info = env.reset()
    print("Initial observation shape:", obs.shape)

    total_reward = 0.0
    for t in range(20):
        action = np.random.randint(0, env.num_actions)
        obs, reward, done, info = env.step(action)
        total_reward += reward
        print(
            f"t={t}, action={action}, reward={reward:.3f}, "
            f"dist={info['distance_to_goal']:.3f}, collided={info['collided']}, done={done}"
        )
        if done:
            break

    print("Total reward:", total_reward)
    env.close()

