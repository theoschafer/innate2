#!/usr/bin/env python3

"""
Minimal HM3D simulator smoke test.

This script just:
- Loads a single HM3D scene + dataset
- Creates a simple RGB-only agent
- Grabs one observation
- Prints a few basic values

If this crashes or segfaults, the issue is in the simulator / data setup,
not in the RL environment or goal logic.
"""

import habitat_sim


def main() -> None:
    scene = (
        "/Users/theo/Documents/innate2/habitat-data/hm3d_example/"
        "hm3d-example-glb-v0.2/00337-CFVBbU9Rsyb/CFVBbU9Rsyb.glb"
    )
    scene_dataset = (
        "/Users/theo/Documents/innate2/habitat-data/hm3d_example/"
        "hm3d-example-semantic-configs-v0.2/"
        "hm3d_annotated_example_basis.scene_dataset_config.json"
    )

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = scene
    sim_cfg.scene_dataset_config_file = scene_dataset
    sim_cfg.enable_physics = False

    sensor_spec = habitat_sim.CameraSensorSpec()
    sensor_spec.uuid = "color_sensor"
    sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
    sensor_spec.resolution = [256, 256]
    sensor_spec.position = [0.0, 1.5, 0.0]

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [sensor_spec]

    cfg = habitat_sim.Configuration(sim_cfg, [agent_cfg])

    print("Creating simulator...")
    sim = habitat_sim.Simulator(cfg)
    print("Simulator created.")

    agent = sim.initialize_agent(0)
    print("Agent initial state:")
    print("  position:", agent.get_state().position)
    print("  rotation:", agent.get_state().rotation)

    obs = sim.get_sensor_observations()
    rgb = obs["color_sensor"]
    print("Got observation from 'color_sensor' with shape:", getattr(rgb, "shape", type(rgb)))

    sim.close()
    print("Simulator closed cleanly.")


if __name__ == "__main__":
    main()

