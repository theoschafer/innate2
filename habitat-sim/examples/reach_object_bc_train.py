#!/usr/bin/env python3
"""
Behavioral cloning training on expert trajectories for the reach-object task.
Loads expert (obs, goal_features, action) data and trains a policy with cross-entropy loss.
Optional evaluation in HabitatReachObjectEnv.
"""

import argparse
import glob
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from reach_object_ppo import CnnPolicyValueNet, _to_tensor
from reach_object_env import HabitatReachObjectEnv, make_default_reach_env

# Expert data uses 4 actions: 0=forward, 1=turn_left, 2=turn_right, 3=stop
NUM_ACTIONS_BC = 4
GOAL_FEATURE_DIM = 3


def load_expert_data(data_dir: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load all episode npz files and return (obs, goal_features, actions) tensors."""
    pattern = os.path.join(data_dir, "episode_*.npz")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No episode_*.npz found in {data_dir}")

    obs_list: List[torch.Tensor] = []
    goal_list: List[torch.Tensor] = []
    act_list: List[torch.Tensor] = []

    for path in files:
        data = np.load(path)
        obs = data["obs"]  # (T, H, W, C)
        goal_f = data["goal_features"]  # (T, 3)
        actions = data["actions"]  # (T,)
        T = obs.shape[0]
        for t in range(T):
            obs_t = _to_tensor(obs[t])
            obs_list.append(obs_t)
            goal_list.append(torch.from_numpy(goal_f[t].astype(np.float32)))
            act_list.append(torch.tensor(actions[t], dtype=torch.long))
    obs_stack = torch.stack(obs_list, dim=0)
    goal_stack = torch.stack(goal_list, dim=0)
    act_stack = torch.stack(act_list, dim=0)
    return obs_stack, goal_stack, act_stack


def train_bc(
    data_dir: str,
    ckpt_dir: str,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
    eval_every: Optional[int] = None,
    eval_episodes: int = 20,
) -> None:
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"Loading expert data from {data_dir}...")
    obs_t, goal_t, act_t = load_expert_data(data_dir)
    n = obs_t.shape[0]
    print(f"Loaded {n} expert steps.")

    dataset = TensorDataset(obs_t, goal_t, act_t)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # Observation shape from data: (C, H, W) = (3, 256, 256) typically
    _, c, h, w = obs_t.shape
    policy = CnnPolicyValueNet(
        input_shape=(c, h, w),
        num_actions=NUM_ACTIONS_BC,
        goal_feature_dim=GOAL_FEATURE_DIM,
    ).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()

    best_success = -1.0
    env_for_eval: Optional[HabitatReachObjectEnv] = None

    for epoch in range(epochs):
        policy.train()
        total_loss = 0.0
        num_batches = 0
        for obs_b, goal_b, act_b in loader:
            obs_b = obs_b.to(device)
            goal_b = goal_b.to(device)
            act_b = act_b.to(device)
            logits, _ = policy(obs_b, goal_b)
            loss = ce(logits, act_b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        avg_loss = total_loss / max(num_batches, 1)
        print(f"Epoch {epoch + 1}/{epochs}  loss={avg_loss:.4f}")

        if eval_every is not None and (epoch + 1) % eval_every == 0:
            if env_for_eval is None:
                try:
                    import git
                    repo = git.Repo(".", search_parent_directories=True)
                    data_path = os.path.join(repo.working_tree_dir, "data")
                except Exception:
                    data_path = os.path.join(os.path.dirname(__file__), "..", "data")
                env_for_eval = make_default_reach_env(data_path=data_path)
            metrics = evaluate_bc_policy(env_for_eval, policy, eval_episodes, device)
            print(f"  Eval success_rate={metrics['success_rate']:.2%}  mean_reward={metrics['mean_reward']:.3f}")
            if metrics["success_rate"] > best_success:
                best_success = metrics["success_rate"]
                path = os.path.join(ckpt_dir, "best_bc.pt")
                torch.save({"policy_state_dict": policy.state_dict(), "epoch": epoch + 1}, path)
                print(f"  Saved best checkpoint to {path}")

    path_latest = os.path.join(ckpt_dir, "latest_bc.pt")
    torch.save({"policy_state_dict": policy.state_dict(), "epoch": epochs}, path_latest)
    print(f"Saved latest to {path_latest}")
    if env_for_eval is not None:
        env_for_eval.close()


def evaluate_bc_policy(
    env: HabitatReachObjectEnv,
    policy: CnnPolicyValueNet,
    episodes: int,
    device: torch.device,
) -> Dict[str, float]:
    """Run policy in env. Policy has 4 actions; action 3 is treated as stop (end episode)."""
    policy.eval()
    rewards: List[float] = []
    successes: List[bool] = []
    final_dists: List[float] = []

    for _ in range(episodes):
        obs_np, info = env.reset()
        obs_t = _to_tensor(obs_np).to(device)
        goal_f = torch.from_numpy(info["goal_features"]).float().unsqueeze(0).to(device)
        ep_reward = 0.0
        done = False
        while not done:
            with torch.no_grad():
                logits, _ = policy(obs_t.unsqueeze(0), goal_f)
                action = logits.argmax(dim=1).item()
            if action == 3:
                # Stop action: end episode without stepping
                break
            obs_np, reward, done, info = env.step(action)
            obs_t = _to_tensor(obs_np).to(device)
            goal_f = torch.from_numpy(info["goal_features"]).float().unsqueeze(0).to(device)
            ep_reward += reward
        rewards.append(ep_reward)
        successes.append(bool(info.get("success", False)))
        final_dists.append(float(info["distance_to_goal"]))

    return {
        "mean_reward": float(np.mean(rewards)),
        "success_rate": float(np.mean(successes)),
        "mean_final_dist": float(np.mean(final_dists)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./expert_trajectories", help="Expert npz directory")
    parser.add_argument("--ckpt-dir", type=str, default="./bc_ckpts", help="Checkpoint output directory")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-every", type=int, default=10, help="Evaluate every N epochs (0 to disable)")
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args()

    device = torch.device(args.device)
    train_bc(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        eval_every=args.eval_every if args.eval_every > 0 else None,
        eval_episodes=args.eval_episodes,
    )


if __name__ == "__main__":
    main()
