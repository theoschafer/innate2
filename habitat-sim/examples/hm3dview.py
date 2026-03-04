#!/usr/bin/env python3

"""
Simple HM3D viewer for a single scene with a live visual window.

This avoids Magnum's windowing APIs (which are version-sensitive) and instead:
- loads the HM3D GLB and dataset config,
- places an agent with an RGB camera,
- shows the robot's point of view in an on-screen window, and
- lets you control the robot with the keyboard (w/a/d) while watching the view.

Requires: opencv-python (pip install opencv-python)

Usage (from habitat-sim root):

  python examples/hm3dview.py \\
      --scene /path/to/CFVBbU9Rsyb.glb \\
      --dataset /path/to/hm3d_annotated_example_basis.scene_dataset_config.json

Controls (focus the viewer window): w = forward, a = turn left, d = turn right, q or ESC = quit.
Optional: --out-dir ./hm3d_frames to also save each frame to disk.
"""

import argparse
import os
from typing import Optional

import cv2
import habitat_sim
import imageio
import numpy as np

# Display scale: simulator renders at 256x256; show larger so it's easy to see.
DISPLAY_SCALE = 2
WINDOW_NAME = "HM3D Robot View (w/a/d: move, q/ESC: quit)"

# Agent and navmesh: 30x30x30 cm agent, camera at 20 cm, can step over 3 cm; navigable = free between 3–35 cm.
CAMERA_HEIGHT_M = 0.20
AGENT_HEIGHT_M = 0.30
AGENT_RADIUS_M = 0.15   # 30 cm box → cylinder radius 15 cm
AGENT_MAX_CLIMB_M = 0.03
# Navmesh: require free space from 3 cm to 35 cm above walkable surface (32 cm clearance).
NAVMESH_CLEARANCE_HEIGHT_M = 0.32   # 35 - 3 cm


def ensure_pathfinder(sim: habitat_sim.Simulator) -> bool:
    """If no navmesh is loaded, recompute one so move_forward is valid. Uses small-agent settings (3–35 cm scan)."""
    if sim.pathfinder.is_loaded:
        return True
    try:
        navmesh_settings = habitat_sim.NavMeshSettings()
        navmesh_settings.set_defaults()
        navmesh_settings.include_static_objects = True
        navmesh_settings.agent_height = NAVMESH_CLEARANCE_HEIGHT_M
        navmesh_settings.agent_radius = AGENT_RADIUS_M
        navmesh_settings.agent_max_climb = AGENT_MAX_CLIMB_M
        success = sim.recompute_navmesh(sim.pathfinder, navmesh_settings)
        return success and sim.pathfinder.is_loaded
    except Exception:
        return False


def make_sim(scene: str, scene_dataset: Optional[str]) -> habitat_sim.Simulator:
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
    return sim


def rgb_to_display(rgb: np.ndarray) -> np.ndarray:
    """Convert simulator RGB (H, W, 3) to BGR and scale for display."""
    if rgb.shape[-1] > 3:
        rgb = rgb[..., :3].copy()
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8) if rgb.max() <= 1 else rgb.astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    if DISPLAY_SCALE != 1:
        bgr = cv2.resize(bgr, (w * DISPLAY_SCALE, h * DISPLAY_SCALE), interpolation=cv2.INTER_LINEAR)
    return bgr


def save_frame(rgb: np.ndarray, out_dir: str, idx: int) -> None:
    os.makedirs(out_dir, exist_ok=True)
    if rgb.shape[-1] > 3:
        rgb = rgb[..., :3]
    path = os.path.join(out_dir, f"frame_{idx:05d}.png")
    imageio.imwrite(path, rgb)
    print(f"Saved {path}")


# Start position for the viewer (x, y, z).
# START_POSITION = [7.558224, -2.5664654, -3.0596972] for CFVBbU9Rsyb
START_POSITION = [7.6407557, 0.5664654, -4.166747] # for NBg5UqG3di3


def interactive_loop(
    sim: habitat_sim.Simulator,
    out_dir: Optional[str],
    show_window: bool,
) -> None:
    # Ensure navmesh so move_forward is valid (otherwise try_step returns start and we never move).
    ensure_pathfinder(sim)

    agent = sim.initialize_agent(0)
    state = agent.get_state()

    # Snap start position to navmesh so we spawn on walkable surface (required for move_forward to work).
    start = np.array(START_POSITION, dtype=np.float32)
    if sim.pathfinder.is_loaded:
        snapped = np.array(sim.pathfinder.snap_point(start), dtype=np.float32)
        if not np.any(np.isnan(snapped)) and sim.pathfinder.is_navigable(snapped):
            start = snapped
            print("Start position snapped to navmesh:", start)
        else:
            fallback = np.array(sim.pathfinder.get_random_navigable_point(), dtype=np.float32)
            start = fallback
            print("Start position not on navmesh; using random navigable point:", start)

    state.position = start
    agent.set_state(state)
    state = agent.get_state()
    print("Initial agent state (start position set):")
    print("  position:", state.position)
    print("  rotation:", state.rotation)

    frame_idx = 0
    obs = sim.get_sensor_observations()
    rgb = obs["color_sensor"]

    if show_window:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, rgb.shape[1] * DISPLAY_SCALE, rgb.shape[0] * DISPLAY_SCALE)

    if out_dir:
        save_frame(rgb, out_dir, frame_idx)

    print("Focus the viewer window and use w/a/d to move, q or ESC to quit.")

    while True:
        if show_window:
            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    print("Window closed.")
                    break
            except cv2.error:
                pass
            display = rgb_to_display(rgb)
            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(0) & 0xFF
            if key == 255:  # no key / -1
                continue
            cmd = "q" if key == 27 else chr(key).lower()  # ESC or letter
        else:
            try:
                cmd = input("Command (w/a/d/q): ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting viewer.")
                break

        if cmd == "q":
            print("Quitting.")
            break
        if cmd not in ("w", "a", "d", ""):
            if show_window:
                continue
            print("Unknown command. Valid: w, a, d, q.")
            continue

        if cmd == "w":
            sim.step("move_forward")
        elif cmd == "a":
            sim.step("turn_left")
        elif cmd == "d":
            sim.step("turn_right")
        # cmd == "" just refreshes the view

        frame_idx += 1
        obs = sim.get_sensor_observations()
        rgb = obs["color_sensor"]

        if out_dir:
            save_frame(rgb, out_dir, frame_idx)

        state = agent.get_state()
        print("position:", state.position, "| rotation:", state.rotation)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scene",
        type=str,
        required=True,
        help="Path to HM3D GLB scene (e.g., CFVBbU9Rsyb.glb).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="/Users/theo/Documents/innate2/habitat-data/hm3d_example/"
        "hm3d-example-semantic-configs-v0.2/hm3d_annotated_example_basis.scene_dataset_config.json",
        help="Path to HM3D scene_dataset_config.json (default: HM3D example basis).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional: directory to save each frame as PNG (e.g. ./hm3d_frames).",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="Disable the live viewer window (e.g. for headless + --out-dir only).",
    )
    args = parser.parse_args()

    sim = None
    try:
        sim = make_sim(args.scene, args.dataset)
        interactive_loop(sim, args.out_dir, show_window=not args.no_window)
    finally:
        if sim is not None:
            sim.close()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

