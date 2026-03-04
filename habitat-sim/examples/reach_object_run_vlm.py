#!/usr/bin/env python3
"""
Run the trained VLM policy with a language instruction (e.g. "go to the elliptic bike").
Resolves instruction to (scene, object) from object_locations.txt, loads that scene,
sets start/goal from file, and runs the policy until success or max steps.
"""

import argparse
import os

import numpy as np
import torch

from reach_object_object_locations import load_object_locations, resolve_instruction_to_env_object
from reach_object_vlm_policy import VLMPolicy
from reach_object_lang_env import HabitatReachObjectLangEnv, make_lang_env


def _to_tensor(obs: np.ndarray) -> torch.Tensor:
    obs = np.asarray(obs)
    if obs.shape[-1] > 3:
        obs = obs[..., :3]
    if obs.dtype != np.float32:
        obs = obs.astype(np.float32) / 255.0
    return torch.from_numpy(obs).permute(2, 0, 1)


def run(
    instruction: str,
    ckpt_path: str,
    object_locations_path: str,
    env_index: int,
    object_index: int,
    max_steps: int,
    device: torch.device,
    model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    num_actions: int = 4,
) -> dict:
    """
    Run policy for one episode. If env_index/object_index are -1, resolve from instruction.
    Returns dict with success, steps, final distance.
    """
    env_specs = load_object_locations(object_locations_path)
    if env_index < 0 or object_index < 0:
        resolved = resolve_instruction_to_env_object(env_specs, instruction)
        if resolved is None:
            raise ValueError(f'Could not resolve instruction "{instruction}" to any (env, object).')
        env_index, object_index = resolved
        print(f"Resolved to env_index={env_index}, object_index={object_index}")

    env = make_lang_env(object_locations_path)
    policy = VLMPolicy(
        model_name=model_name,
        num_actions=num_actions,
        freeze_vlm=True,
        device=device,
    )
    # Build action head by one forward pass (VLM loads on first forward)
    obs_np, info = env.reset(env_index=env_index, object_index=object_index)
    with torch.no_grad():
        _ = policy(_to_tensor(obs_np).unsqueeze(0).to(device), info["instruction"])
    state = torch.load(ckpt_path, map_location="cpu")
    if "policy_state_dict" in state:
        policy.load_state_dict(state["policy_state_dict"], strict=False)
    else:
        policy.load_state_dict(state, strict=False)
    if policy.action_head is not None and "action_head" in state and state.get("action_head") is not None:
        policy.action_head.load_state_dict(state["action_head"])
    policy.eval()

    # Reset again for the actual episode
    obs_np, info = env.reset(env_index=env_index, object_index=object_index)
    instruction_actual = info["instruction"]
    steps = 0
    while steps < max_steps:
        obs_t = _to_tensor(obs_np).unsqueeze(0).to(device)
        with torch.no_grad():
            action, _, _ = policy.act(obs_t, instruction_actual, deterministic=True)
        action_int = int(action.item())
        if action_int == 3:
            break
        obs_np, reward, done, info = env.step(action_int)
        steps += 1
        if done:
            break
    env.close()

    return {
        "success": bool(info.get("success", False)),
        "steps": steps,
        "distance_to_goal": float(info.get("distance_to_goal", -1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VLM policy with language instruction.")
    parser.add_argument("--instruction", type=str, required=True, help='e.g. "go to the elliptic bike"')
    parser.add_argument("--ckpt", type=str, default="./bc_vlm_ckpts/best_bc_vlm.pt")
    parser.add_argument("--object-locations", type=str, required=True)
    parser.add_argument("--env-index", type=int, default=-1, help="Override; -1 = resolve from instruction")
    parser.add_argument("--object-index", type=int, default=-1)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--num-actions", type=int, default=4)
    args = parser.parse_args()

    device = torch.device(args.device)
    result = run(
        instruction=args.instruction,
        ckpt_path=args.ckpt,
        object_locations_path=args.object_locations,
        env_index=args.env_index,
        object_index=args.object_index,
        max_steps=args.max_steps,
        device=device,
        model_name=args.model_name,
        num_actions=args.num_actions,
    )
    print("Result:", result)


if __name__ == "__main__":
    main()
