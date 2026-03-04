#!/usr/bin/env python3
"""
BC training for VLM policy: load expert (obs, instruction, action) and train action head
(and optionally LoRA) with cross-entropy loss. Eval in language-conditioned env.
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
from torch.utils.data import Dataset, DataLoader

try:
    import transformers  # noqa: F401
except ImportError:
    raise ImportError(
        "VLM BC training requires 'transformers'. Install with: pip install transformers accelerate"
    ) from None

from reach_object_vlm_policy import VLMPolicy
from reach_object_lang_env import make_lang_env, HabitatReachObjectLangEnv


def _to_tensor(obs: np.ndarray) -> torch.Tensor:
    """HWC uint8 [0,255] -> CHW float32 [0,1]."""
    obs = np.asarray(obs)
    if obs.shape[-1] > 3:
        obs = obs[..., :3]
    if obs.dtype != np.float32:
        obs = obs.astype(np.float32) / 255.0
    return torch.from_numpy(obs).permute(2, 0, 1)


class ExpertLangDataset(Dataset):
    """Dataset of (obs, instruction, action) from expert npz files."""

    def __init__(self, data_dir: str):
        pattern = os.path.join(data_dir, "episode_*.npz")
        self.files = sorted(glob.glob(pattern))
        if not self.files:
            raise FileNotFoundError(f"No episode_*.npz found in {data_dir}")
        self._cumlen: List[int] = []
        n = 0
        for path in self.files:
            data = np.load(path, allow_pickle=True)
            n += data["obs"].shape[0]
            self._cumlen.append(n)

    def __len__(self) -> int:
        return self._cumlen[-1] if self._cumlen else 0

    def _idx_to_file_and_t(self, idx: int) -> Tuple[str, int]:
        for i, cum in enumerate(self._cumlen):
            if idx < cum:
                t = idx - (self._cumlen[i - 1] if i > 0 else 0)
                return self.files[i], t
        raise IndexError(idx)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, torch.Tensor]:
        path, t = self._idx_to_file_and_t(idx)
        data = np.load(path, allow_pickle=True)
        obs = _to_tensor(data["obs"][t])
        action = torch.tensor(data["actions"][t], dtype=torch.long)
        instruction = str(data["instruction"]) if "instruction" in data else "go to the goal"
        return obs, instruction, action


def collate_lang_batch(batch: List[Tuple[torch.Tensor, str, torch.Tensor]]):
    obs = torch.stack([b[0] for b in batch], dim=0)
    instructions = [b[1] for b in batch]
    actions = torch.stack([b[2] for b in batch], dim=0)
    return obs, instructions, actions


def train_bc_vlm(
    data_dir: str,
    ckpt_dir: str,
    object_locations_path: str,
    model_name: str,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
    eval_every: Optional[int] = None,
    eval_episodes: int = 20,
    num_actions: int = 4,
) -> None:
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"Loading expert data from {data_dir}...")
    dataset = ExpertLangDataset(data_dir)
    n = len(dataset)
    print(f"Loaded {n} expert steps.")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_lang_batch,
        pin_memory=(device.type == "cuda"),
    )

    policy = VLMPolicy(
        model_name=model_name,
        num_actions=num_actions,
        freeze_vlm=True,
        device=device,
    )
    # Build action head with one forward pass (VLM loads lazily; action_head is created in forward).
    first_batch = next(iter(loader))
    obs_b, instructions_b, _ = first_batch
    obs_b = obs_b.to(device)
    with torch.no_grad():
        _ = policy(obs_b, instructions_b)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("VLMPolicy has no trainable parameters (action_head should have been built).")
    optimizer = optim.Adam(trainable, lr=lr)
    ce = nn.CrossEntropyLoss()

    best_success = -1.0
    env_for_eval: Optional[HabitatReachObjectLangEnv] = None

    for epoch in range(epochs):
        policy.train()
        total_loss = 0.0
        num_batches = 0
        for obs_b, instructions_b, act_b in loader:
            obs_b = obs_b.to(device)
            act_b = act_b.to(device)
            logits, _ = policy(obs_b, instructions_b)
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
                env_for_eval = make_lang_env(object_locations_path)
            metrics = evaluate_vlm_policy(env_for_eval, policy, eval_episodes, device)
            print(f"  Eval success_rate={metrics['success_rate']:.2%}  mean_reward={metrics['mean_reward']:.3f}")
            if metrics["success_rate"] > best_success:
                best_success = metrics["success_rate"]
                path = os.path.join(ckpt_dir, "best_bc_vlm.pt")
                state = {
                    "policy_state_dict": policy.state_dict(),
                    "epoch": epoch + 1,
                    "action_head": policy.action_head.state_dict() if policy.action_head is not None else None,
                }
                torch.save(state, path)
                print(f"  Saved best checkpoint to {path}")

    path_latest = os.path.join(ckpt_dir, "latest_bc_vlm.pt")
    torch.save({
        "policy_state_dict": policy.state_dict(),
        "epoch": epochs,
        "action_head": policy.action_head.state_dict() if policy.action_head is not None else None,
    }, path_latest)
    print(f"Saved latest to {path_latest}")
    if env_for_eval is not None:
        env_for_eval.close()


def evaluate_vlm_policy(
    env: HabitatReachObjectLangEnv,
    policy: VLMPolicy,
    episodes: int,
    device: torch.device,
) -> Dict[str, float]:
    policy.eval()
    rewards: List[float] = []
    successes: List[bool] = []
    for _ in range(episodes):
        obs_np, info = env.reset()
        instruction = info["instruction"]
        obs_t = _to_tensor(obs_np).unsqueeze(0).to(device)
        ep_reward = 0.0
        done = False
        while not done:
            with torch.no_grad():
                action, _, _ = policy.act(obs_t, instruction, deterministic=True)
            action_int = int(action.item())
            if action_int == 3:
                break
            obs_np, reward, done, info = env.step(action_int)
            obs_t = _to_tensor(obs_np).unsqueeze(0).to(device)
            ep_reward += reward
        rewards.append(ep_reward)
        successes.append(bool(info.get("success", False)))
    return {
        "mean_reward": float(np.mean(rewards)),
        "success_rate": float(np.mean(successes)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./expert_trajectories_lang")
    parser.add_argument("--ckpt-dir", type=str, default="./bc_vlm_ckpts")
    parser.add_argument("--object-locations", type=str, required=True, help="Path to object_locations.txt")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-every", type=int, default=10, help="0 to disable")
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--num-actions", type=int, default=4)
    args = parser.parse_args()

    device = torch.device(args.device)
    train_bc_vlm(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        object_locations_path=args.object_locations,
        model_name=args.model_name,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        eval_every=args.eval_every if args.eval_every > 0 else None,
        eval_episodes=args.eval_episodes,
        num_actions=args.num_actions,
    )


if __name__ == "__main__":
    main()
