#!/usr/bin/env python3
"""
VLM backbone (Qwen2.5-VL) + action head for language-conditioned navigation.
Input: RGB image + instruction text. Output: action logits (no generation).
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import numpy as np

# Lazy imports for transformers so the rest of the codebase can import this module without GPU/transformers
def _get_processor_and_model(model_name: str, device: torch.device, dtype: Optional[torch.dtype] = None):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    dtype = dtype or torch.float32
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=None,
        trust_remote_code=True,
    )
    model = model.to(device)
    return processor, model


def _prepare_messages(instruction: str):
    """Build chat messages for one image + instruction (no image yet; image added per call)."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": instruction},
            ],
        }
    ]


def rgb_uint8_to_pil(rgb: np.ndarray):
    """Convert (H, W, 3) uint8 RGB to PIL Image."""
    from PIL import Image
    if rgb.shape[-1] > 3:
        rgb = rgb[..., :3]
    return Image.fromarray(rgb)


class VLMPolicy(nn.Module):
    """
    Qwen2.5-VL encoder (image + instruction -> embedding) + MLP action head.
    Forward returns logits over actions; no text generation.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        num_actions: int = 4,
        hidden_size: Optional[int] = None,
        freeze_vlm: bool = True,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_actions = num_actions
        self.freeze_vlm = freeze_vlm
        self._device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = None
        self._vlm = None
        self._hidden_size = hidden_size  # set after first forward or load

        # Action head (hidden_size set after we know VLM output dim)
        self.action_head = None
        self._head_input_dim = None

    def _ensure_loaded(self):
        if self._vlm is not None:
            return
        self._processor, self._vlm = _get_processor_and_model(
            self.model_name, self._device, dtype=torch.float16
        )
        if hasattr(self, "freeze_vlm") and self.freeze_vlm:
            for p in self._vlm.parameters():
                p.requires_grad = False
        self._hidden_size = getattr(self._vlm.config, "hidden_size", 2048)

    def _get_embedding(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run VLM forward with output_hidden_states, return pooled embedding."""
        self._ensure_loaded()
        inputs = {
            "pixel_values": pixel_values.to(self._vlm.device),
            "input_ids": input_ids.to(self._vlm.device),
        }
        if attention_mask is not None:
            inputs["attention_mask"] = attention_mask.to(self._vlm.device)
        if image_grid_thw is not None:
            inputs["image_grid_thw"] = image_grid_thw.to(self._vlm.device)

        with torch.set_grad_enabled(self.training and not getattr(self, "freeze_vlm", True)):
            out = self._vlm(**inputs, output_hidden_states=True)
        hidden = out.hidden_states[-1]
        emb = hidden[:, -1, :]
        return emb

    def build_action_head(self, embedding_dim: int):
        if self._head_input_dim == embedding_dim and self.action_head is not None:
            return
        self._head_input_dim = embedding_dim
        self.action_head = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.num_actions),
        ).to(self._device)

    def forward(
        self,
        obs: torch.Tensor,
        instruction: str,
        processor_outputs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        obs: (B, C, H, W) or (B, H, W, C) float in [0,1] or uint8; will be normalized.
        instruction: single string (used for all in batch) or list of B strings.
        processor_outputs: if provided, use these instead of calling processor (for speed).
        Returns: logits (B, num_actions), optional value (not used for BC).
        """
        if processor_outputs is None:
            processor_outputs = self._prepare_batch(obs, instruction)
        emb = self._get_embedding(
            pixel_values=processor_outputs["pixel_values"],
            input_ids=processor_outputs["input_ids"],
            attention_mask=processor_outputs.get("attention_mask"),
            image_grid_thw=processor_outputs.get("image_grid_thw"),
        )
        self.build_action_head(emb.shape[-1])
        # Action head is float32; VLM may return float16 — cast so dtypes match.
        logits = self.action_head(emb.float())
        return logits, None

    def _prepare_batch(self, obs: torch.Tensor, instruction: str):
        """Convert obs + instruction to processor inputs. Supports batch size 1 or loops over batch."""
        self._ensure_loaded()
        if obs.dim() == 3:
            obs = obs.unsqueeze(0)
        B = obs.shape[0]
        if isinstance(instruction, str):
            instruction = [instruction] * B
        # Qwen processor: one conversation with image + text per sample; we process one at a time and stack if B>1
        all_inputs = []
        for i in range(B):
            o = obs[i]
            if o.dim() == 3 and o.shape[0] == 3:
                o = o.permute(1, 2, 0)
            o = o.cpu().numpy()
            if o.max() <= 1.0:
                o = (o * 255).astype(np.uint8)
            else:
                o = o.astype(np.uint8)
            pil_img = rgb_uint8_to_pil(o)
            messages = [
                {"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": instruction[i]}]}
            ]
            inp = self._processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            all_inputs.append(inp)
        # Stack/pad to batch (simplified: assume same shape or pad)
        if B == 1:
            out = {k: v.to(self._vlm.device) if hasattr(v, "to") else v for k, v in all_inputs[0].items()}
        else:
            out = {}
            for key in all_inputs[0].keys():
                tensors = [a[key] for a in all_inputs]
                if key == "input_ids" or key == "attention_mask":
                    from torch.nn.utils.rnn import pad_sequence
                    pad_val = 0 if key == "input_ids" else 0
                    # Each t is (1, seq_len); squeeze to (seq_len,) so pad_sequence pads sequence dim to max_len
                    seqs = [t.squeeze(0).to(self._vlm.device) for t in tensors]
                    out[key] = pad_sequence(seqs, batch_first=True, padding_value=pad_val)
                elif key == "pixel_values":
                    out[key] = torch.cat(tensors, dim=0).to(self._vlm.device)
                elif key == "image_grid_thw" and tensors[0] is not None:
                    out[key] = torch.cat(tensors, dim=0).to(self._vlm.device)
                else:
                    out[key] = tensors[0].to(self._vlm.device) if hasattr(tensors[0], "to") else tensors[0]
        return out

    def act(
        self,
        obs: torch.Tensor,
        instruction: str,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Return action, log_prob, value (value is None)."""
        logits, _ = self.forward(obs, instruction)
        if deterministic:
            action = logits.argmax(dim=-1)
            dist = torch.distributions.Categorical(logits=logits)
            log_prob = dist.log_prob(action)
        else:
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
        return action, log_prob, None


def load_vlm_policy(
    ckpt_path: str,
    model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    num_actions: int = 4,
    device: Optional[torch.device] = None,
) -> VLMPolicy:
    policy = VLMPolicy(model_name=model_name, num_actions=num_actions, device=device)
    state = torch.load(ckpt_path, map_location="cpu")
    if "policy_state_dict" in state:
        state = state["policy_state_dict"]
    policy.load_state_dict(state, strict=False)
    return policy
