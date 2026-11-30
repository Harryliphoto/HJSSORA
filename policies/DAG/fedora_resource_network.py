from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(output_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FedoraResourceActor(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.backbone = _MLP(int(obs_dim), int(hidden_dim), 1)

    def forward(self, obs, state=None, info=None):
        del state, info
        target_device = next(self.parameters()).device
        if not isinstance(obs, torch.Tensor):
            obs = torch.as_tensor(obs, dtype=torch.float32, device=target_device)
        else:
            obs = obs.to(device=target_device, dtype=torch.float32)
        logits = torch.tanh(self.backbone(obs))
        return logits, None


class FedoraResourceCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.backbone = _MLP(int(obs_dim) + int(action_dim), int(hidden_dim), 1)

    def forward(self, obs, act, info=None):
        del info
        target_device = next(self.parameters()).device
        if not isinstance(obs, torch.Tensor):
            obs = torch.as_tensor(obs, dtype=torch.float32, device=target_device)
        else:
            obs = obs.to(device=target_device, dtype=torch.float32)
        if not isinstance(act, torch.Tensor):
            act = torch.as_tensor(act, dtype=torch.float32, device=target_device)
        else:
            act = act.to(device=target_device, dtype=torch.float32)
        if act.ndim == 1:
            act = act.unsqueeze(-1)
        joined = torch.cat([obs, act], dim=-1)
        return self.backbone(joined)


def build_resource_obs_vector(
    *,
    task_feature: np.ndarray,
    selected_node_feature: np.ndarray,
    all_node_features: np.ndarray,
    assigned_action: int,
    num_actions: int,
    tx_time: float,
    ready_task_count: int,
    max_tasks_per_slot: int,
) -> np.ndarray:
    action_one_hot = np.zeros((int(num_actions),), dtype=np.float32)
    if 0 <= int(assigned_action) < int(num_actions):
        action_one_hot[int(assigned_action)] = 1.0
    extra = np.asarray(
        [
            float(np.clip(tx_time, 0.0, 1e6)),
            float(ready_task_count) / float(max(1, int(max_tasks_per_slot))),
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [
            np.asarray(task_feature, dtype=np.float32).reshape(-1),
            np.asarray(selected_node_feature, dtype=np.float32).reshape(-1),
            np.asarray(all_node_features, dtype=np.float32).reshape(-1),
            action_one_hot,
            extra,
        ],
        axis=0,
    ).astype(np.float32, copy=False)


def normalize_resource_allocations(
    *,
    actions: Sequence[float],
    assigned_actions: Sequence[int],
    task_ids: Sequence[str],
    node_capacities: Dict[int, float],
    node_utilization_factors: Optional[Dict[int, float]] = None,
    min_allocation_ratio: float = 1e-3,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    grouped_scores: Dict[int, List[Tuple[str, float]]] = {}
    raw_scores: Dict[str, float] = {}

    for task_id, assigned_action, raw_action in zip(task_ids, assigned_actions, actions):
        raw_value = float(np.clip(raw_action, -1.0, 1.0))
        positive_score = float(np.log1p(np.exp(raw_value * 4.0)))
        raw_scores[str(task_id)] = positive_score
        grouped_scores.setdefault(int(assigned_action), []).append((str(task_id), positive_score))

    allocations: Dict[str, float] = {str(task_id): 0.0 for task_id in task_ids}
    for action_idx, items in grouped_scores.items():
        capacity = max(0.0, float(node_capacities.get(int(action_idx), 0.0) or 0.0))
        if capacity <= 0.0:
            continue
        utilization = 1.0
        if node_utilization_factors is not None:
            utilization = float(np.clip(node_utilization_factors.get(int(action_idx), 1.0), 0.0, 1.0))
        effective_capacity = capacity * utilization
        if effective_capacity <= 0.0:
            continue
        total_score = float(sum(score for _, score in items))
        min_ratio = float(max(0.0, min(1.0, min_allocation_ratio)))
        min_alloc = float(effective_capacity * min_ratio)
        if total_score <= 1e-9:
            share = effective_capacity / float(len(items))
            for task_id, _ in items:
                allocations[str(task_id)] = float(share)
            continue
        if min_alloc > 0.0 and (min_alloc * len(items)) < effective_capacity:
            residual_capacity = effective_capacity - (min_alloc * len(items))
            for task_id, score in items:
                allocations[str(task_id)] = float(min_alloc + residual_capacity * (score / total_score))
            continue
        for task_id, score in items:
            allocations[str(task_id)] = float(effective_capacity * (score / total_score))
    return allocations, raw_scores


def stack_scalar_actions(values: Iterable[float]) -> np.ndarray:
    return np.asarray([[float(value)] for value in values], dtype=np.float32)
