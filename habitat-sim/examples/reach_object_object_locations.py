#!/usr/bin/env python3
"""
Parse object_locations.txt: per-environment GLB path and (start, goal, instruction) per object.
Used by the language-conditioned navigation env and expert/inference scripts.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class ObjectSpec:
    """One navigable object: start pose, goal position, and instruction string."""
    start_position: np.ndarray  # (3,) xyz
    goal_position: np.ndarray   # (3,) xyz
    instruction: str            # e.g. "go to the laundry machine"
    object_label: str           # raw label, e.g. "laundry machine"


@dataclass
class EnvSpec:
    """One environment (scene): GLB path, optional dataset config, and list of object specs."""
    glb_path: str
    scene_dataset: Optional[str] = None
    objects: List[ObjectSpec] = field(default_factory=list)


def _parse_position(line: str) -> Optional[np.ndarray]:
    """Extract [x, y, z] from a line like 'position: [ 8.64  -2.56 -2.43 ] | rotation: ...'."""
    m = re.search(r"position:\s*\[\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\]", line)
    if not m:
        return None
    return np.array([float(m.group(1)), float(m.group(2)), float(m.group(3))], dtype=np.float32)


def _normalize_object_label(label: str) -> str:
    """Turn a goal label into a short object name for 'go to the X'."""
    s = label.strip()
    # Fix typo
    if "eliptic" in s.lower():
        s = s.replace("eliptic", "elliptic").replace("Eliptic", "Elliptic")
    return s


def _instruction_for_object(object_label: str) -> str:
    return "go to the " + _normalize_object_label(object_label)


def load_object_locations(filepath: str) -> List[EnvSpec]:
    """
    Parse object_locations.txt into a list of EnvSpec.
    File format: sections separated by 'Environment N' and '#####'; each section has
    one GLB path then alternating start/goal blocks (label line + position line).
    """
    with open(filepath, "r") as f:
        text = f.read()

    envs: List[EnvSpec] = []
    # Split by separator lines (#####) or "Environment N" so each block is one env's content
    blocks = re.split(r"\n#+\s*\n|\nEnvironment\s+\d+\s*\n", text)
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        # Skip leading "Environment N" if present
        if re.match(r"^Environment\s+\d+\s*$", lines[0], re.IGNORECASE):
            lines = lines[1:]
        if not lines:
            continue
        # First line is the GLB path
        glb_path = None
        if lines[0].endswith(".glb"):
            glb_path = lines[0]
            lines = lines[1:]
        if not glb_path or not lines:
            continue

        objects: List[ObjectSpec] = []
        i = 0
        while i < len(lines):
            # Expect label line then position line (start)
            label_start = lines[i]
            i += 1
            if i >= len(lines):
                break
            pos_line = lines[i]
            start_pos = _parse_position(pos_line)
            i += 1
            if start_pos is None:
                continue
            # Next: goal label then position (goal)
            if i >= len(lines):
                break
            label_goal = lines[i]
            i += 1
            if i >= len(lines):
                break
            pos_line_goal = lines[i]
            goal_pos = _parse_position(pos_line_goal)
            i += 1
            if goal_pos is None:
                continue
            # Goal label is the object name (remove "start position" etc. from start label)
            object_label = _normalize_object_label(label_goal)
            instruction = _instruction_for_object(label_goal)
            objects.append(
                ObjectSpec(
                    start_position=start_pos,
                    goal_position=goal_pos,
                    instruction=instruction,
                    object_label=object_label,
                )
            )
        if objects:
            # scene_dataset can be set by caller (lang env uses a default config path for HM3D)
            envs.append(EnvSpec(glb_path=glb_path, scene_dataset=None, objects=objects))

    return envs


def get_instruction_for_goal(env_specs: List[EnvSpec], env_index: int, object_index: int) -> str:
    return env_specs[env_index].objects[object_index].instruction


def get_goal_position(env_specs: List[EnvSpec], env_index: int, object_index: int) -> np.ndarray:
    return env_specs[env_index].objects[object_index].goal_position.copy()


def get_start_position(env_specs: List[EnvSpec], env_index: int, object_index: int) -> np.ndarray:
    return env_specs[env_index].objects[object_index].start_position.copy()


def resolve_instruction_to_env_object(
    env_specs: List[EnvSpec], instruction: str
) -> Optional[Tuple[int, int]]:
    """
    Return (env_index, object_index) for the first object whose instruction matches.
    instruction is normalized (e.g. 'go to the elliptic bike'); matching is case-insensitive
    and allows partial match (instruction contains object label or vice versa).
    """
    inst_lower = instruction.strip().lower()
    for ei, env in enumerate(env_specs):
        for oi, obj in enumerate(env.objects):
            if obj.instruction.lower() in inst_lower or inst_lower in obj.instruction.lower():
                return (ei, oi)
            if obj.object_label.lower() in inst_lower or inst_lower in obj.object_label.lower():
                return (ei, oi)
    return None


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "/Users/theo/Documents/innate2/habitat-data/hm3d_example/object_locations.txt"
    specs = load_object_locations(path)
    for i, env in enumerate(specs):
        print(f"Env {i}: {env.glb_path}")
        for j, obj in enumerate(env.objects):
            print(f"  object {j}: {obj.instruction}  start={obj.start_position}  goal={obj.goal_position}")
    r = resolve_instruction_to_env_object(specs, "go to the elliptic bike")
    print("Resolve 'go to the elliptic bike':", r)
