from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def _to_tensor(value: Any, *, dtype: torch.dtype, device: Optional[torch.device] = None) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.to(dtype=dtype)
        if device is not None:
            tensor = tensor.to(device)
        return tensor
    if device is None:
        return torch.as_tensor(value, dtype=dtype)
    return torch.as_tensor(value, dtype=dtype, device=device)


def extract_offload_obs(
    obs: Any,
    *,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if hasattr(obs, "task_features"):
        task_features = getattr(obs, "task_features")
        node_features = getattr(obs, "node_features")
        task_mask = getattr(obs, "task_mask")
        task_index = getattr(obs, "task_index")
        action_mask = getattr(obs, "action_mask", None)
    elif isinstance(obs, dict):
        task_features = obs["task_features"]
        node_features = obs["node_features"]
        task_mask = obs["task_mask"]
        task_index = obs["task_index"]
        action_mask = obs.get("action_mask")
    else:
        raise TypeError("Unsupported observation type for Fedora offload network")

    target_device = device
    if target_device is None and isinstance(task_features, torch.Tensor):
        target_device = task_features.device

    task_features = _to_tensor(task_features, dtype=torch.float32, device=target_device)
    node_features = _to_tensor(node_features, dtype=torch.float32, device=target_device)
    task_mask = _to_tensor(task_mask, dtype=torch.bool, device=target_device)
    task_index = _to_tensor(task_index, dtype=torch.long, device=target_device)
    if action_mask is not None:
        action_mask = _to_tensor(action_mask, dtype=torch.bool, device=target_device)

    if task_features.ndim == 2:
        task_features = task_features.unsqueeze(0)
    if node_features.ndim == 2:
        node_features = node_features.unsqueeze(0)
    if task_mask.ndim == 1:
        task_mask = task_mask.unsqueeze(0)
    if task_index.ndim == 0:
        task_index = task_index.unsqueeze(0)
    if action_mask is not None and action_mask.ndim == 1:
        action_mask = action_mask.unsqueeze(0)

    return task_features, node_features, task_mask, task_index, action_mask


class _CrossGraphBlock(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.task_to_node = nn.MultiheadAttention(
            embed_dim=int(model_dim),
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.node_to_task = nn.MultiheadAttention(
            embed_dim=int(model_dim),
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.task_ffn = nn.Sequential(
            nn.Linear(int(model_dim), int(model_dim) * 2),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(model_dim) * 2, int(model_dim)),
        )
        self.node_ffn = nn.Sequential(
            nn.Linear(int(model_dim), int(model_dim) * 2),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(model_dim) * 2, int(model_dim)),
        )
        self.task_norm1 = nn.LayerNorm(int(model_dim))
        self.task_norm2 = nn.LayerNorm(int(model_dim))
        self.node_norm1 = nn.LayerNorm(int(model_dim))
        self.node_norm2 = nn.LayerNorm(int(model_dim))

    def forward(
        self,
        *,
        task_tokens: torch.Tensor,
        node_tokens: torch.Tensor,
        task_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        task_key_padding = None
        if task_mask is not None:
            task_key_padding = ~task_mask.bool()

        node_update, _ = self.task_to_node(
            query=node_tokens,
            key=task_tokens,
            value=task_tokens,
            key_padding_mask=task_key_padding,
            need_weights=False,
        )
        node_tokens = self.node_norm1(node_tokens + node_update)
        node_tokens = self.node_norm2(node_tokens + self.node_ffn(node_tokens))

        task_update, _ = self.node_to_task(
            query=task_tokens,
            key=node_tokens,
            value=node_tokens,
            need_weights=False,
        )
        task_tokens = self.task_norm1(task_tokens + task_update)
        task_tokens = self.task_norm2(task_tokens + self.task_ffn(task_tokens))
        return task_tokens, node_tokens


class FedoraOffloadQNetwork(nn.Module):
    def __init__(
        self,
        *,
        task_dim: int,
        node_dim: int,
        model_dim: int,
        num_actions: int,
        max_tasks: int,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        q_heads: int = 4,
    ) -> None:
        super().__init__()
        self.max_tasks = int(max_tasks)
        self.num_actions = int(num_actions)
        self.model_dim = int(model_dim)
        self.q_heads = int(q_heads)

        self.task_proj = nn.Linear(int(task_dim), int(model_dim))
        self.node_proj = nn.Linear(int(node_dim), int(model_dim))
        self.task_pos = nn.Embedding(int(max_tasks), int(model_dim))
        self.node_pos = nn.Embedding(int(num_actions), int(model_dim))
        self.blocks = nn.ModuleList(
            [_CrossGraphBlock(int(model_dim), int(num_heads), float(dropout)) for _ in range(int(num_layers))]
        )
        self.q_value_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(int(model_dim) * 2, int(model_dim)),
                    nn.GELU(),
                    nn.Linear(int(model_dim), 1),
                )
                for _ in range(int(q_heads))
            ]
        )
        self._last_head_q: Optional[torch.Tensor] = None

    def encode(
        self,
        *,
        task_features: torch.Tensor,
        node_features: torch.Tensor,
        task_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = task_features.shape[0]
        task_len = task_features.shape[1]
        node_len = node_features.shape[1]

        task_tokens = self.task_proj(task_features)
        node_tokens = self.node_proj(node_features)

        task_pos_ids = torch.arange(task_len, device=task_features.device).unsqueeze(0).expand(batch_size, -1)
        node_pos_ids = torch.arange(node_len, device=node_features.device).unsqueeze(0).expand(batch_size, -1)
        task_tokens = task_tokens + self.task_pos(task_pos_ids)
        node_tokens = node_tokens + self.node_pos(node_pos_ids)

        for block in self.blocks:
            task_tokens, node_tokens = block(
                task_tokens=task_tokens,
                node_tokens=node_tokens,
                task_mask=task_mask,
            )
        return task_tokens, node_tokens

    def forward(self, obs: Any, state: Optional[Any] = None, info: Optional[Any] = None):
        del state, info
        target_device = next(self.parameters()).device
        task_features, node_features, task_mask, task_index, action_mask = extract_offload_obs(obs, device=target_device)
        task_tokens, node_tokens = self.encode(
            task_features=task_features,
            node_features=node_features,
            task_mask=task_mask,
        )

        batch_indices = torch.arange(task_tokens.shape[0], device=task_tokens.device)
        selected_task = task_tokens[batch_indices, task_index]
        selected_task = selected_task.unsqueeze(1).expand(-1, node_tokens.shape[1], -1)
        joint_repr = torch.cat([selected_task, node_tokens], dim=-1)

        head_values = []
        for q_head in self.q_value_heads:
            head_values.append(q_head(joint_repr).squeeze(-1))
        stacked = torch.stack(head_values, dim=1)
        self._last_head_q = stacked.detach()
        logits = stacked.mean(dim=1)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask.bool(), -1e9)
        return logits, None

    def q_values_from_slot(
        self,
        *,
        task_features: np.ndarray,
        node_features: np.ndarray,
        task_mask: np.ndarray,
        task_indices: np.ndarray,
        device: torch.device,
    ) -> torch.Tensor:
        obs = {
            "task_features": np.repeat(task_features[None, ...], int(len(task_indices)), axis=0),
            "node_features": np.repeat(node_features[None, ...], int(len(task_indices)), axis=0),
            "task_mask": np.repeat(task_mask[None, ...], int(len(task_indices)), axis=0),
            "task_index": task_indices,
        }
        logits, _ = self.forward(
            {
                key: _to_tensor(value, dtype=(torch.long if key == "task_index" else torch.float32), device=device)
                if key != "task_mask"
                else _to_tensor(value, dtype=torch.bool, device=device)
                for key, value in obs.items()
            }
        )
        return logits
