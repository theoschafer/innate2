#!/usr/bin/env python3
"""
Visualize the navmesh: what areas the program considers accessible for the robot.

This script:
- Loads the same scene + precomputed navmesh used by the expert/BC pipeline.
- Reports robot (agent) dimensions used in our code and the navmesh's baked-in settings.
- Explains how the occupancy (topdown) map is generated and whether it is consistent.
- Saves images: binary navigable area, optional island view, and a summary text file.

Usage (from habitat-sim/examples):
  python reach_object_navmesh_visualize.py [--scene ...] [--dataset ...] [--navmesh ...] --out-dir ./navmesh_viz
"""

import argparse
import os
from typing import Any, Optional, Tuple

import numpy as np

from reach_object_map_utils import _make_sim_and_load_navmesh, topdown_binary_to_rgb

try:
    import imageio
except ImportError:
    imageio = None

# -----------------------------------------------------------------------------
# Robot dimensions in our code (reach_object_* and map_utils) — 30x30x30 cm agent
# -----------------------------------------------------------------------------
# Same as reach_object_env and reach_object_map_utils: camera 20 cm, agent 30 cm
# tall, 15 cm radius; navmesh uses 3–35 cm clearance, 3 cm max climb.
AGENT_HEIGHT_DEFAULT = 0.30   # meters (agent cylinder height)
AGENT_RADIUS_DEFAULT = 0.15   # meters (cylinder radius; 30 cm box)
CAMERA_HEIGHT_DEFAULT = 0.20  # meters (sensor_spec.position y)
NAVMESH_CLEARANCE_HEIGHT = 0.32   # 35 - 3 cm for navigability scan
AGENT_MAX_CLIMB_DEFAULT = 0.03   # meters

# When we LOAD a precomputed navmesh, it may have been built with different agent
# size. If not loaded, map_utils and env recompute with the above settings.
# -----------------------------------------------------------------------------

# How the occupancy map is generated (from Habitat PathFinder.cpp):
# - get_topdown_view(meters_per_pixel, height, eps=0.5):
#   For each 2D grid cell (x, z) at the given height, the pathfinder checks
#   isNavigable((x, height, z), maxYDelta=eps). So a cell is WHITE (navigable)
#   if there exists a point on the navmesh within eps meters vertically (default
#   eps=0.5) and within 1e-2 m in the x-z plane. So the map is a horizontal
#   slice at `height` with ±0.5 m vertical slack. The navmesh is 3D, so
#   choosing a different height can change which areas appear white.
# -----------------------------------------------------------------------------


def _default_paths() -> Tuple[str, str, str]:
    base = "/Users/theo/Documents/innate2/habitat-data/hm3d_example"
    scene = f"{base}/hm3d-example-glb-v0.2/00337-CFVBbU9Rsyb/CFVBbU9Rsyb.glb"
    dataset = f"{base}/hm3d-example-semantic-configs-v0.2/hm3d_annotated_example_basis.scene_dataset_config.json"
    navmesh = f"{base}/hm3d-example-habitat-v0.2/00337-CFVBbU9Rsyb/CFVBbU9Rsyb.basis.navmesh"
    return scene, dataset, navmesh


def run(
    scene: str,
    scene_dataset: Optional[str],
    navmesh_path: str,
    out_dir: str,
    meters_per_pixel: float = 0.05,
    heights: Optional[list] = None,
    eps: float = 0.5,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    sim, pathfinder = _make_sim_and_load_navmesh(scene, scene_dataset, navmesh_path)
    try:
        if not pathfinder.is_loaded:
            print("NavMesh not loaded; cannot visualize.")
            return

        bounds = pathfinder.get_bounds()
        lo, hi = bounds[0], bounds[1]
        nav_area = pathfinder.navigable_area

        # Navmesh settings (baked in when the .navmesh was built; may be None if not stored)
        nav_settings = pathfinder.nav_mesh_settings
        nav_agent_height = getattr(nav_settings, "agent_height", None) if nav_settings else None
        nav_agent_radius = getattr(nav_settings, "agent_radius", None) if nav_settings else None

        lines = [
            "=== Navmesh & robot dimensions ===",
            "",
            "Robot dimensions used in our code (reach_object_*, map_utils):",
            f"  Agent height: {AGENT_HEIGHT_DEFAULT} m, radius: {AGENT_RADIUS_DEFAULT} m (30x30x30 cm agent)",
            f"  Camera height: {CAMERA_HEIGHT_DEFAULT} m",
            f"  Navmesh clearance: {NAVMESH_CLEARANCE_HEIGHT} m (3–35 cm scan), max_climb: {AGENT_MAX_CLIMB_DEFAULT} m",
            "",
            "Loaded navmesh (from .navmesh file):",
            f"  Bounds: lo={lo}, hi={hi}",
            f"  Navigable area (m²): {nav_area}",
        ]
        if nav_settings is not None:
            lines.append(f"  Navmesh was built with agent_height: {nav_agent_height} m, agent_radius: {nav_agent_radius} m")
            if nav_agent_height is not None and nav_agent_radius is not None:
                if (abs(nav_agent_height - NAVMESH_CLEARANCE_HEIGHT) > 1e-3
                        or abs(nav_agent_radius - AGENT_RADIUS_DEFAULT) > 1e-3):
                    lines.append("  -> Mismatch with our defaults (clearance 3–35 cm, radius 0.15 m).")
                else:
                    lines.append("  -> Matches our navmesh defaults.")
        else:
            lines.append("  (nav_mesh_settings not available for this loaded navmesh.)")
        lines.extend([
            "",
            "How the occupancy (topdown) map is generated:",
            "  - PathFinder.get_topdown_view(meters_per_pixel, height, eps=0.5)",
            "  - For each grid cell (x, z) at the given height, the pathfinder checks",
            "    isNavigable((x, height, z), maxYDelta=eps). So a cell is navigable (white)",
            "    if there is a point on the navmesh within eps m vertically (default 0.5 m)",
            "    and within 1e-2 m in the x-z plane.",
            "  - So the map is a horizontal slice at `height` with ±eps vertical slack.",
            "  - The same navmesh is used for pathfinding and for this map => consistent.",
            "",
        ])

        # Heights to visualize (default: floor and mid and a typical agent height)
        if heights is None:
            heights = [float(lo[1]), float(lo[1]) + 0.5, 1.0, float(hi[1]) * 0.5]

        for h in heights:
            # Binary topdown at this height (Python API: eps is 3rd arg, default 0.5)
            try:
                grid = pathfinder.get_topdown_view(meters_per_pixel, h, eps)
            except TypeError:
                grid = pathfinder.get_topdown_view(meters_per_pixel, h)
            rgb = topdown_binary_to_rgb(np.asarray(grid))
            # Add a thin border with height label (as text we can't render easily; use filename)
            fname = os.path.join(out_dir, f"navmesh_topdown_height_{h:.2f}m_eps{eps}.png")
            if imageio:
                imageio.imwrite(fname, rgb)
            lines.append(f"Saved binary topdown at height={h:.2f} m -> {os.path.basename(fname)}")

        # Island view at floor level (different colors per connected component)
        try:
            island_grid = pathfinder.get_topdown_island_view(meters_per_pixel, float(lo[1]), eps)
        except TypeError:
            island_grid = pathfinder.get_topdown_island_view(meters_per_pixel, float(lo[1]))
        island = np.asarray(island_grid)
        # Color by island index: -1 = black, 0,1,2,... = distinct colors
        h, w = island.shape
        rgb_island = np.zeros((h, w, 3), dtype=np.uint8)
        rgb_island[:, :] = 0
        uniq = np.unique(island)
        uniq = uniq[uniq >= 0]
        for i, idx in enumerate(uniq):
            mask = island == idx
            # Simple colormap: cycle through RGB-ish colors
            r = int((i * 31) % 256)
            g = int((i * 67) % 256)
            b = int((i * 101) % 256)
            rgb_island[mask] = [r, g, b]
        fname_island = os.path.join(out_dir, f"navmesh_islands_height_{float(lo[1]):.2f}m.png")
        if imageio:
            imageio.imwrite(fname_island, rgb_island)
        lines.append(f"Saved island view (floor height) -> {os.path.basename(fname_island)} (each color = one connected region)")

        # Summary file
        summary_path = os.path.join(out_dir, "navmesh_info.txt")
        with open(summary_path, "w") as f:
            f.write("\n".join(lines))
        print("\n".join(lines))
        print(f"\nSummary written to {summary_path}")
    finally:
        sim.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize navmesh accessible area and report robot dimensions.")
    scene, dataset, navmesh = _default_paths()
    parser.add_argument("--scene", type=str, default=scene)
    parser.add_argument("--dataset", type=str, default=dataset)
    parser.add_argument("--navmesh", type=str, default=navmesh)
    parser.add_argument("--out-dir", type=str, default="./navmesh_viz")
    parser.add_argument("--meters-per-pixel", type=float, default=0.05)
    parser.add_argument("--heights", type=float, nargs="*", default=None,
                        help="Y values for topdown slices (default: floor, +0.5, 1.0, mid)")
    parser.add_argument("--eps", type=float, default=0.5,
                        help="Vertical slack (m) for isNavigable in topdown view (default 0.5)")
    args = parser.parse_args()

    run(
        scene=args.scene,
        scene_dataset=args.dataset,
        navmesh_path=args.navmesh,
        out_dir=args.out_dir,
        meters_per_pixel=args.meters_per_pixel,
        heights=args.heights,
        eps=args.eps,
    )


if __name__ == "__main__":
    main()
