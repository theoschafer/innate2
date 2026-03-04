#!/usr/bin/env python3

import argparse
import os
import shutil
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import git
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from reach_object_env import (
    HabitatReachObjectEnv,
    make_default_reach_env,
)


def clean_trajectories_dir(dir_path: str) -> None:
    """Remove all files in the trajectories directory to avoid clutter from previous runs."""
    if not os.path.isdir(dir_path):
        return
    for name in os.listdir(dir_path):
        path = os.path.join(dir_path, name)
        try:
            if os.path.isfile(path):
                os.unlink(path)
            elif os.path.isdir(path):
                shutil.rmtree(path)
        except OSError as e:
            print(f"Warning: could not remove {path}: {e}")


def _to_tensor(obs: np.ndarray) -> torch.Tensor:
    # Convert HWC uint8 [0,255] to CHW float32 [0,1]. Use RGB only (sim may return RGBA).
    obs = np.asarray(obs)
    if obs.shape[-1] > 3:
        obs = obs[..., :3]
    if obs.dtype != np.float32:
        obs = obs.astype(np.float32) / 255.0
    obs_t = torch.from_numpy(obs).permute(2, 0, 1)
    return obs_t


class CnnPolicyValueNet(nn.Module):
    def __init__(
        self,
        input_shape: Tuple[int, int, int],
        num_actions: int,
        goal_feature_dim: int = 3,
    ) -> None:
        super().__init__()
        self.goal_feature_dim = goal_feature_dim
        c, h, w = input_shape
        self.features = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w)
            feat_dim = self.features(dummy).shape[1]
        combined_dim = feat_dim + goal_feature_dim

        self.policy_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_actions),
        )
        self.value_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        goal_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.features(x)
        if goal_features is not None:
            feat = torch.cat([feat, goal_features], dim=1)
        else:
            feat = torch.cat(
                [feat, torch.zeros(feat.shape[0], self.goal_feature_dim, device=feat.device, dtype=feat.dtype)],
                dim=1,
            )
        logits = self.policy_head(feat)
        value = self.value_head(feat).squeeze(-1)
        return logits, value

    def act(
        self,
        x: torch.Tensor,
        goal_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(x, goal_features)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    learning_rate: float = 3e-4
    batch_size: int = 64
    update_epochs: int = 4


class RolloutBuffer:
    def __init__(
        self,
        capacity: int,
        obs_shape: Tuple[int, int, int],
        goal_feature_dim: int = 3,
    ) -> None:
        self.capacity = capacity
        c, h, w = obs_shape
        self.obs = torch.zeros((capacity, c, h, w), dtype=torch.float32)
        self.goal_features = torch.zeros((capacity, goal_feature_dim), dtype=torch.float32)
        self.actions = torch.zeros(capacity, dtype=torch.long)
        self.log_probs = torch.zeros(capacity, dtype=torch.float32)
        self.rewards = torch.zeros(capacity, dtype=torch.float32)
        self.dones = torch.zeros(capacity, dtype=torch.float32)
        self.values = torch.zeros(capacity, dtype=torch.float32)
        self.returns = torch.zeros(capacity, dtype=torch.float32)
        self.advantages = torch.zeros(capacity, dtype=torch.float32)
        self.idx = 0

    def add(
        self,
        obs: torch.Tensor,
        goal_features: torch.Tensor,
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        if self.idx >= self.capacity:
            return
        self.obs[self.idx].copy_(obs)
        self.goal_features[self.idx].copy_(goal_features)
        self.actions[self.idx] = action
        self.log_probs[self.idx] = log_prob
        self.rewards[self.idx] = reward
        self.dones[self.idx] = float(done)
        self.values[self.idx] = value
        self.idx += 1

    def compute_returns_and_advantages(
        self, last_value: float, gamma: float, gae_lambda: float
    ) -> None:
        gae = 0.0
        for t in reversed(range(self.idx)):
            mask = 1.0 - self.dones[t]
            next_value = last_value if t == self.idx - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_value * mask - self.values[t]
            gae = delta + gamma * gae_lambda * mask * gae
            self.advantages[t] = gae
            self.returns[t] = self.advantages[t] + self.values[t]

    def get_batches(self, batch_size: int):
        idxs = np.arange(self.idx)
        np.random.shuffle(idxs)
        for start in range(0, self.idx, batch_size):
            end = start + batch_size
            b = idxs[start:end]
            yield (
                self.obs[b],
                self.goal_features[b],
                self.actions[b],
                self.log_probs[b],
                self.returns[b],
                self.advantages[b],
            )


def train(
    total_steps: int,
    rollout_steps: int,
    env: HabitatReachObjectEnv,
    device: torch.device,
    ppo_cfg: PPOConfig,
    log_trajectories_dir: Optional[str] = None,
) -> None:
    import csv

    if log_trajectories_dir:
        clean_trajectories_dir(log_trajectories_dir)
        os.makedirs(log_trajectories_dir, exist_ok=True)

    h, w, _ = env.observation_shape
    obs_shape_chw = (3, h, w)
    goal_feature_dim = HabitatReachObjectEnv.GOAL_FEATURE_DIM
    policy = CnnPolicyValueNet(
        input_shape=obs_shape_chw,
        num_actions=env.num_actions,
        goal_feature_dim=goal_feature_dim,
    ).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=ppo_cfg.learning_rate)

    buffer = RolloutBuffer(rollout_steps, obs_shape_chw, goal_feature_dim=goal_feature_dim)

    obs_np, info = env.reset()
    obs_t = _to_tensor(obs_np).to(device)
    goal_f = torch.from_numpy(info["goal_features"]).float().unsqueeze(0).to(device)

    episode_rewards: List[float] = []
    episode_successes: List[bool] = []
    episode_final_dists: List[float] = []
    episode_reward = 0.0
    step = 0
    episode_id = 0
    trajectory_rows: List[dict] = []

    while step < total_steps:
        buffer.idx = 0
        for _ in range(rollout_steps):
            with torch.no_grad():
                action, log_prob, value = policy.act(obs_t.unsqueeze(0), goal_f)
            action_int = int(action.item())

            next_obs_np, reward, done, info = env.step(action_int)
            episode_reward += reward

            if log_trajectories_dir and trajectory_rows is not None:
                trajectory_rows.append({
                    "step": info["step_count"],
                    "action": action_int,
                    "distance_to_goal": info["distance_to_goal"],
                    "reward": reward,
                    "done": done,
                })

            buffer.add(
                obs=obs_t.cpu(),
                goal_features=goal_f.squeeze(0).cpu(),
                action=action_int,
                log_prob=float(log_prob.item()),
                reward=float(reward),
                done=bool(done),
                value=float(value.item()),
            )

            obs_t = _to_tensor(next_obs_np).to(device)
            goal_f = torch.from_numpy(info["goal_features"]).float().unsqueeze(0).to(device)
            step += 1

            if done:
                episode_rewards.append(episode_reward)
                episode_successes.append(bool(info.get("success", False)))
                episode_final_dists.append(float(info["distance_to_goal"]))
                episode_id += 1
                if log_trajectories_dir and trajectory_rows:
                    path = os.path.join(log_trajectories_dir, f"episode_{episode_id:05d}.csv")
                    with open(path, "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=["step", "action", "distance_to_goal", "reward", "done"])
                        w.writeheader()
                        w.writerows(trajectory_rows)
                    trajectory_rows = []
                episode_reward = 0.0
                next_obs_np, info = env.reset()
                obs_t = _to_tensor(next_obs_np).to(device)
                goal_f = torch.from_numpy(info["goal_features"]).float().unsqueeze(0).to(device)

            if step >= total_steps or buffer.idx >= rollout_steps:
                break

        with torch.no_grad():
            _, last_value = policy.forward(obs_t.unsqueeze(0), goal_f)
        buffer.compute_returns_and_advantages(
            last_value=float(last_value.item()),
            gamma=ppo_cfg.gamma,
            gae_lambda=ppo_cfg.gae_lambda,
        )

        advantages = buffer.advantages[: buffer.idx]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        buffer.advantages[: buffer.idx] = advantages

        for _ in range(ppo_cfg.update_epochs):
            for (
                obs_b,
                goal_b,
                act_b,
                old_log_b,
                ret_b,
                adv_b,
            ) in buffer.get_batches(ppo_cfg.batch_size):
                obs_b = obs_b.to(device)
                goal_b = goal_b.to(device)
                act_b = act_b.to(device)
                old_log_b = old_log_b.to(device)
                ret_b = ret_b.to(device)
                adv_b = adv_b.to(device)

                logits, values = policy(obs_b, goal_b)
                dist = torch.distributions.Categorical(logits=logits)
                log_probs = dist.log_prob(act_b)

                ratio = torch.exp(log_probs - old_log_b)
                surr1 = ratio * adv_b
                surr2 = torch.clamp(
                    ratio, 1.0 - ppo_cfg.clip_epsilon, 1.0 + ppo_cfg.clip_epsilon
                ) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = (ret_b - values).pow(2).mean()

                entropy_loss = dist.entropy().mean()

                loss = (
                    policy_loss
                    + ppo_cfg.value_coef * value_loss
                    - ppo_cfg.entropy_coef * entropy_loss
                )

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_norm=0.5)
                optimizer.step()

        mean_reward = float(np.mean(episode_rewards[-10:])) if episode_rewards else 0.0
        success_rate = float(np.mean(episode_successes[-10:])) if episode_successes else 0.0
        mean_final_dist = float(np.mean(episode_final_dists[-10:])) if episode_final_dists else float("nan")
        print(
            f"Global step {step}/{total_steps}, episodes={len(episode_rewards)}, "
            f"mean_reward(last10)={mean_reward:.3f}, success_rate(last10)={success_rate:.2%}, "
            f"mean_final_dist(last10)={mean_final_dist:.3f}"
        )


def evaluate(
    env: HabitatReachObjectEnv,
    policy: CnnPolicyValueNet,
    episodes: int,
    device: torch.device,
) -> Dict[str, float]:
    policy.eval()
    rewards: List[float] = []
    successes: List[bool] = []
    collisions: List[int] = []

    for _ in range(episodes):
        obs_np, info = env.reset()
        obs_t = _to_tensor(obs_np).to(device)
        goal_f = torch.from_numpy(info["goal_features"]).float().unsqueeze(0).to(device)
        ep_reward = 0.0
        ep_collisions = 0
        done = False
        while not done:
            with torch.no_grad():
                logits, _ = policy(obs_t.unsqueeze(0), goal_f)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
            action_int = int(action.item())
            obs_np, reward, done, info = env.step(action_int)
            obs_t = _to_tensor(obs_np).to(device)
            goal_f = torch.from_numpy(info["goal_features"]).float().unsqueeze(0).to(device)
            ep_reward += reward
            if info.get("collided", False):
                ep_collisions += 1
        rewards.append(ep_reward)
        successes.append(bool(info.get("success", False)))
        collisions.append(ep_collisions)

    return {
        "mean_reward": float(np.mean(rewards)),
        "success_rate": float(np.mean(successes)),
        "mean_collisions": float(np.mean(collisions)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total_steps", type=int, default=50000)
    parser.add_argument("--rollout_steps", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--log_trajectories",
        type=str,
        default=None,
        help="Directory to write per-episode trajectory CSV files (step, action, distance_to_goal, reward, done). Cleared at start of training.",
    )
    parser.add_argument(
        "--clean_trajectories_only",
        type=str,
        default=None,
        metavar="DIR",
        help="Only clean the given trajectories directory and exit (no training).",
    )
    args = parser.parse_args()

    if args.clean_trajectories_only is not None:
        clean_trajectories_dir(args.clean_trajectories_only)
        print(f"Cleaned: {args.clean_trajectories_only}")
        return

    repo = git.Repo(".", search_parent_directories=True)
    root = repo.working_tree_dir
    data_path = os.path.join(root, "data")

    env = make_default_reach_env(data_path=data_path)

    device = torch.device(args.device)
    ppo_cfg = PPOConfig()
    train(
        total_steps=args.total_steps,
        rollout_steps=args.rollout_steps,
        env=env,
        device=device,
        ppo_cfg=ppo_cfg,
        log_trajectories_dir=args.log_trajectories,
    )


if __name__ == "__main__":
    main()

