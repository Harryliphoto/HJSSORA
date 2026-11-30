"""Tianshou PPO policy wrapper for RayCloudSim offloading.

This policy uses a Transformer encoder over the token sequence:
- task tokens: GAT embeddings for ready tasks in a slot
- node tokens: node states for CPU-sharing (free_cpu_ratio, cpu_util_ratio,
  projected_share_if_assigned, log_active_tasks)

For each task token, it outputs a logits vector over all nodes, masked by
service availability. Rewards are per-task completion time plus an episode
terminal bonus (distributed to all tasks in the episode).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from tianshou.data import Batch, VectorReplayBuffer
from tianshou.policy import PPOPolicy

from core.GlobalParameter import GlobalParameter


@dataclass
class _EpisodeTransition:
    obs: Dict[str, object]
    action: int
    reward: float
    logp: float
    value: float
    mask: List[int]


class _TransformerBackbone(nn.Module):
    def __init__(
        self,
        *,
        task_dim: int,
        node_dim: int,
        model_dim: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
        max_tasks: int,
        num_nodes: int,
    ) -> None:
        super().__init__()
        self.max_tasks = int(max_tasks)
        self.num_nodes = int(num_nodes)
        self.model_dim = int(model_dim)

        self.task_proj = nn.Linear(int(task_dim), int(model_dim))
        self.node_proj = nn.Linear(int(node_dim), int(model_dim))
        self.token_type = nn.Embedding(2, int(model_dim))
        self.pos_embed = nn.Embedding(int(max_tasks) + int(num_nodes), int(model_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=int(model_dim),
            nhead=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=int(num_layers))

    def forward(
        self,
        *,
        task_embs: torch.Tensor,
        node_feats: torch.Tensor,
        task_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, task_len, _ = task_embs.shape
        _, node_len, _ = node_feats.shape

        task_proj = self.task_proj(task_embs)
        node_proj = self.node_proj(node_feats)
        seq = torch.cat([task_proj, node_proj], dim=1)

        type_ids = torch.zeros((batch_size, task_len + node_len), device=seq.device, dtype=torch.long)
        if node_len > 0:
            type_ids[:, task_len:] = 1
        pos_ids = torch.arange(task_len + node_len, device=seq.device).unsqueeze(0).expand(batch_size, -1)

        seq = seq + self.token_type(type_ids) + self.pos_embed(pos_ids)

        padding_mask = None
        if task_mask is not None:
            task_pad = ~task_mask.bool()
            node_pad = torch.zeros((batch_size, node_len), device=seq.device, dtype=torch.bool)
            padding_mask = torch.cat([task_pad, node_pad], dim=1)

        out = self.encoder(seq, src_key_padding_mask=padding_mask)
        return out, padding_mask


class _TransformerActor(nn.Module):
    def __init__(self, backbone: _TransformerBackbone):
        super().__init__()
        self.backbone = backbone
        self.scale = float(backbone.model_dim) ** 0.5

    def forward(self, obs, state=None, info=None):
        (
            task_embs,
            node_feats,
            task_mask,
            task_index,
            action_mask,
        ) = _extract_transformer_obs(obs)

        out, _ = self.backbone(task_embs=task_embs, node_feats=node_feats, task_mask=task_mask)
        task_out = out[:, : self.backbone.max_tasks, :]
        node_out = out[:, self.backbone.max_tasks :, :]

        batch_indices = torch.arange(task_out.shape[0], device=task_out.device)
        task_vec = task_out[batch_indices, task_index]

        logits = torch.einsum("bd,bnd->bn", task_vec, node_out) / self.scale

        if action_mask is not None:
            if action_mask.dtype != torch.bool:
                action_mask = action_mask.bool()
            logits = logits.masked_fill(~action_mask, -1e9)

        return logits, state


class _TransformerCritic(nn.Module):
    def __init__(self, backbone: _TransformerBackbone):
        super().__init__()
        self.backbone = backbone
        self.value_head = nn.Linear(int(backbone.model_dim), 1)

    def forward(self, obs, state=None, info=None):
        task_embs, node_feats, task_mask, task_index, _ = _extract_transformer_obs(obs)
        out, _ = self.backbone(task_embs=task_embs, node_feats=node_feats, task_mask=task_mask)
        task_out = out[:, : self.backbone.max_tasks, :]
        batch_indices = torch.arange(task_out.shape[0], device=task_out.device)
        task_vec = task_out[batch_indices, task_index]
        value = self.value_head(task_vec)
        return value.squeeze(-1)


class TianshouPPOOffloadingPolicy:
    def __init__(
        self,
        *,
        scenario,
        node_order: Sequence[str],
        task_embedding_dim: Optional[int] = None,
        model_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        max_tasks_per_slot: int = 256,
        lr: float = 1e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.1,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        update_epochs: int = 4,
        batch_size: int = 1024,
        min_update_size: int = 256,
        max_update_samples: Optional[int] = None,
        target_kl: Optional[float] = 0.005,
        buffer_size: int = 20000,
        reward_clip: Optional[Tuple[float, float]] = (-1000.0, 0.0),
        terminal_reward_scale: float = 0.05,
        normalize_rewards: bool = True,
        reward_norm_eps: float = 1e-6,
        deterministic: bool = False,
        device: Optional[str] = None,
        task_select_threshold: float = 0.5,
        task_select_top_k: Optional[int] = None,
    ) -> None:
        self.scenario = scenario
        self.node_order = list(node_order)
        self.num_actions = len(self.node_order)
        self.deterministic = bool(deterministic)
        self.update_epochs = int(update_epochs)
        self.batch_size = int(batch_size)
        self.min_update_size = int(min_update_size)
        self.max_update_samples = int(max_update_samples) if max_update_samples is not None else None
        self.target_kl = float(target_kl) if target_kl is not None else None
        self.reward_clip = reward_clip
        self.terminal_reward_scale = float(terminal_reward_scale)
        self.normalize_rewards = bool(normalize_rewards)
        self.reward_norm_eps = float(reward_norm_eps)
        self.max_tasks_per_slot = int(max_tasks_per_slot)
        self.task_select_threshold = float(task_select_threshold)
        self.task_select_top_k = int(task_select_top_k) if task_select_top_k is not None else None

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if task_embedding_dim is None:
            task_embedding_dim = int(GlobalParameter.get_gat_embedding_dim())
        self.task_embedding_dim = int(task_embedding_dim)
        self.node_feat_dim = 4
        self.model_dim = int(model_dim)

        # 添加obs_dim属性，便于模型保存
        # 这里obs_dim定义为每个task的embedding维度+每个node的特征维度
        self.obs_dim = self.max_tasks_per_slot * self.task_embedding_dim + self.num_actions * self.node_feat_dim

        self.backbone_actor = _TransformerBackbone(
            task_dim=self.task_embedding_dim,
            node_dim=self.node_feat_dim,
            model_dim=self.model_dim,
            num_heads=int(num_heads),
            num_layers=int(num_layers),
            dropout=float(dropout),
            max_tasks=self.max_tasks_per_slot,
            num_nodes=self.num_actions,
        ).to(self.device)
        self.backbone_critic = _TransformerBackbone(
            task_dim=self.task_embedding_dim,
            node_dim=self.node_feat_dim,
            model_dim=self.model_dim,
            num_heads=int(num_heads),
            num_layers=int(num_layers),
            dropout=float(dropout),
            max_tasks=self.max_tasks_per_slot,
            num_nodes=self.num_actions,
        ).to(self.device)

        self.actor = _TransformerActor(self.backbone_actor)
        self.critic = _TransformerCritic(self.backbone_critic)

        optim = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=float(lr),
        )

        dist_fn = lambda logits: torch.distributions.Categorical(logits=logits)
        obs_space = spaces.Dict(
            {
                "task_embs": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.max_tasks_per_slot, self.task_embedding_dim),
                    dtype=np.float32,
                ),
                "node_feats": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.num_actions, self.node_feat_dim),
                    dtype=np.float32,
                ),
                "task_mask": spaces.MultiBinary(self.max_tasks_per_slot),
                "task_index": spaces.Discrete(self.max_tasks_per_slot),
                "action_mask": spaces.MultiBinary(self.num_actions),
            }
        )
        try:
            self.policy = PPOPolicy(
                actor=self.actor,
                critic=self.critic,
                optim=optim,
                dist_fn=dist_fn,
                action_space=spaces.Discrete(self.num_actions),
                observation_space=obs_space,
                discount_factor=float(gamma),
                gae_lambda=float(gae_lambda),
                clip_ratio=float(clip_ratio),
                vf_coef=float(vf_coef),
                ent_coef=float(ent_coef),
                max_grad_norm=float(max_grad_norm),
            )
        except TypeError:
            self.policy = PPOPolicy(
                actor=self.actor,
                critic=self.critic,
                optim=optim,
                dist_fn=dist_fn,
                action_space=spaces.Discrete(self.num_actions),
                observation_space=obs_space,
                discount_factor=float(gamma),
                gae_lambda=float(gae_lambda),
                eps_clip=float(clip_ratio),
                vf_coef=float(vf_coef),
                ent_coef=float(ent_coef),
                max_grad_norm=float(max_grad_norm),
            )

        try:
            self.policy.to(self.device)
        except Exception:
            pass

        self.buffer = VectorReplayBuffer(int(buffer_size), 1)
        self._episode_transitions: List[_EpisodeTransition] = []

    def reset_episode(self) -> None:
        self._episode_transitions = []

    def action_to_node_name(self, action: int) -> str:
        return self.node_order[int(action)]

    def _task_embedding(self, task) -> np.ndarray:
        if task is None or not hasattr(task, "_gat_embedding") or task._gat_embedding is None:
            return np.zeros((self.task_embedding_dim,), dtype=np.float32)
        emb = task._gat_embedding
        if isinstance(emb, torch.Tensor):
            emb = emb.detach().cpu().numpy()
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        if emb.shape[0] == self.task_embedding_dim:
            return emb
        if emb.shape[0] > self.task_embedding_dim:
            return emb[: self.task_embedding_dim]
        padded = np.zeros((self.task_embedding_dim,), dtype=np.float32)
        padded[: emb.shape[0]] = emb
        return padded

    def _node_features(self) -> np.ndarray:
        nodes = self.scenario.get_nodes()
        global_max_cpu = max(
            (float(getattr(node, "max_cpu_freq", 0.0) or 0.0) for node in nodes.values()),
            default=1.0,
        )
        if global_max_cpu <= 0:
            global_max_cpu = 1.0
        feats: List[List[float]] = []
        for name in self.node_order:
            node = nodes.get(name)
            if node is None:
                feats.append([0.0, 0.0, 0.0, 0.0])
                continue
            max_cpu = float(getattr(node, "max_cpu_freq", 0.0) or 0.0)
            free_cpu = float(getattr(node, "free_cpu_freq", max_cpu) or 0.0)
            if max_cpu <= 0:
                feats.append([0.0, 0.0, 0.0, 0.0])
                continue

            free_cpu_ratio = float(np.clip(free_cpu / max_cpu, 0.0, 1.0))
            cpu_util_ratio = float(np.clip(1.0 - free_cpu_ratio, 0.0, 1.0))
            active_tasks = int(len(getattr(node, "active_tasks", [])))
            projected_share_if_assigned = float((max_cpu / float(active_tasks + 1)) / global_max_cpu)
            log_active_tasks = float(np.log1p(active_tasks))

            feats.append([
                free_cpu_ratio,
                cpu_util_ratio,
                projected_share_if_assigned,
                log_active_tasks,
            ])
        return np.asarray(feats, dtype=np.float32)

    def _make_action_mask(self, candidates: Sequence[str]) -> np.ndarray:
        candidate_set = set(str(x) for x in candidates)
        return np.asarray([1 if name in candidate_set else 0 for name in self.node_order], dtype=np.int8)

    def _build_slot_obs(
        self,
        *,
        tasks: Sequence,
        candidates_list: Sequence[Sequence[str]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if len(tasks) > self.max_tasks_per_slot:
            raise ValueError(
                f"ready tasks ({len(tasks)}) exceed max_tasks_per_slot={self.max_tasks_per_slot}; "
                "increase --ppo-max-tasks-per-slot."
            )
        task_embs = np.zeros((self.max_tasks_per_slot, self.task_embedding_dim), dtype=np.float32)
        task_mask = np.zeros((self.max_tasks_per_slot,), dtype=np.int8)
        action_masks = np.zeros((self.max_tasks_per_slot, self.num_actions), dtype=np.int8)

        for idx, (task, candidates) in enumerate(zip(tasks, candidates_list)):
            task_embs[idx] = self._task_embedding(task)
            task_mask[idx] = 1
            action_masks[idx] = self._make_action_mask(candidates)

        node_feats = self._node_features()
        return task_embs, node_feats, task_mask, action_masks

    @torch.no_grad()
    def select_actions(self, tasks: Sequence, candidates_list: Sequence[Sequence[str]]):
        if not tasks:
            return []

        task_embs, node_feats, task_mask, action_masks = self._build_slot_obs(
            tasks=tasks,
            candidates_list=candidates_list,
        )

        task_tensor = torch.tensor(task_embs, device=self.device, dtype=torch.float32).unsqueeze(0)
        node_tensor = torch.tensor(node_feats, device=self.device, dtype=torch.float32).unsqueeze(0)
        task_mask_tensor = torch.tensor(task_mask, device=self.device, dtype=torch.bool).unsqueeze(0)

        task_count = len(tasks)
        out, _ = self.backbone_actor(task_embs=task_tensor, node_feats=node_tensor, task_mask=task_mask_tensor)
        task_out = out[:, : self.max_tasks_per_slot, :]
        node_out = out[:, self.max_tasks_per_slot :, :]
        task_out = task_out[:, :task_count, :]

        logits = torch.einsum("btd,bnd->btn", task_out, node_out) / (self.model_dim ** 0.5)
        logits = logits.squeeze(0)
        action_mask_tensor = torch.tensor(action_masks[:task_count], device=self.device, dtype=torch.bool)
        logits = logits.masked_fill(~action_mask_tensor, -1e9)

        dist = torch.distributions.Categorical(logits=logits)
        if self.deterministic:
            actions = torch.argmax(dist.probs, dim=-1)
        else:
            actions = dist.sample()

        logp = dist.log_prob(actions)

        values = []
        for idx in range(task_count):
            obs = {
                "task_embs": task_embs,
                "node_feats": node_feats,
                "task_mask": task_mask,
                "task_index": int(idx),
                "action_mask": action_masks[idx],
            }
            value = float(self.critic(_obs_to_tensor(obs, device=self.device)).item())
            values.append(value)

        results = []
        for idx in range(task_count):
            obs = {
                "task_embs": task_embs,
                "node_feats": node_feats,
                "task_mask": task_mask,
                "task_index": int(idx),
                "action_mask": action_masks[idx],
            }
            results.append(
                (
                    int(actions[idx].item()),
                    obs,
                    float(logp[idx].item()),
                    float(values[idx]),
                    action_masks[idx].tolist(),
                )
            )
        return results

    @torch.no_grad()
    def select_action(self, task, candidates: Sequence[str]):
        results = self.select_actions([task], [candidates])
        action, obs, logp, value, mask = results[0]
        return action, obs, logp, value, mask

    @torch.no_grad()
    def select_tasks(self, tasks: Sequence, candidates_list: Sequence[Sequence[str]]):
        """Select which ready tasks to offload in the current slot.

        Returns a list of booleans aligned with `tasks`.
        Heuristic: keep tasks whose max action probability >= threshold,
        optionally keep top-k tasks by confidence.
        """
        if not tasks:
            return []

        task_embs, node_feats, task_mask, action_masks = self._build_slot_obs(
            tasks=tasks,
            candidates_list=candidates_list,
        )

        task_tensor = torch.tensor(task_embs, device=self.device, dtype=torch.float32).unsqueeze(0)
        node_tensor = torch.tensor(node_feats, device=self.device, dtype=torch.float32).unsqueeze(0)
        task_mask_tensor = torch.tensor(task_mask, device=self.device, dtype=torch.bool).unsqueeze(0)

        task_count = len(tasks)
        out, _ = self.backbone_actor(task_embs=task_tensor, node_feats=node_tensor, task_mask=task_mask_tensor)
        task_out = out[:, : self.max_tasks_per_slot, :]
        node_out = out[:, self.max_tasks_per_slot :, :]
        task_out = task_out[:, :task_count, :]

        logits = torch.einsum("btd,bnd->btn", task_out, node_out) / (self.model_dim ** 0.5)
        logits = logits.squeeze(0)
        action_mask_tensor = torch.tensor(action_masks[:task_count], device=self.device, dtype=torch.bool)
        logits = logits.masked_fill(~action_mask_tensor, -1e9)

        probs = torch.softmax(logits, dim=-1)
        max_probs, _ = torch.max(probs, dim=-1)

        selected = [False] * task_count
        valid_mask = action_mask_tensor.any(dim=-1).tolist()

        if self.task_select_top_k is not None and self.task_select_top_k > 0:
            scores = max_probs.detach().cpu().numpy().tolist()
            indexed = [(idx, score) for idx, score in enumerate(scores) if valid_mask[idx]]
            indexed.sort(key=lambda x: x[1], reverse=True)
            for idx, _ in indexed[: self.task_select_top_k]:
                selected[idx] = True
            return selected

        threshold = float(self.task_select_threshold)
        for idx in range(task_count):
            if not valid_mask[idx]:
                selected[idx] = False
                continue
            if threshold <= 0:
                selected[idx] = True
            else:
                selected[idx] = float(max_probs[idx].item()) >= threshold
        return selected

    def store_transition(
        self,
        *,
        obs: Dict[str, object],
        action: int,
        logp: float,
        value: float,
        reward: float,
        mask: List[int],
    ) -> None:
        reward_value = float(reward)
        if self.reward_clip is not None:
            low, high = self.reward_clip
            reward_value = float(np.clip(reward_value, low, high))
        self._episode_transitions.append(
            _EpisodeTransition(
                obs=obs,
                action=int(action),
                reward=reward_value,
                logp=float(logp),
                value=float(value),
                mask=list(mask),
            )
        )

    def finish_episode(self, terminal_reward: float) -> None:
        if not self._episode_transitions:
            return
        bonus = float(terminal_reward) / float(max(1, len(self._episode_transitions)))

        rewards = [float(t.reward) + bonus for t in self._episode_transitions]
        if self.normalize_rewards and len(rewards) > 1:
            mean = float(np.mean(rewards))
            std = float(np.std(rewards))
            denom = std if std > 0 else self.reward_norm_eps
            rewards = [(r - mean) / (denom + self.reward_norm_eps) for r in rewards]

        for transition, reward in zip(self._episode_transitions, rewards):
            obs_tensor = _obs_to_tensor(transition.obs, device=self.device)
            obs_next_tensor = _obs_to_tensor(transition.obs, device=self.device)
            batch = Batch(
                obs=obs_tensor,
                act=np.asarray([transition.action], dtype=np.int64),
                rew=np.asarray([reward], dtype=np.float32),
                terminated=np.asarray([True]),
                truncated=np.asarray([False]),
                done=np.asarray([True]),
                obs_next=obs_next_tensor,
                info=np.asarray([{}], dtype=object),
                policy=Batch(
                    logp=np.asarray([transition.logp], dtype=np.float32),
                    value=np.asarray([transition.value], dtype=np.float32),
                ),
            )
            self.buffer.add(batch)
        self._episode_transitions = []

    def update(self) -> Dict[str, float]:
        if len(self.buffer) == 0:
            return {}
        if len(self.buffer) < self.min_update_size:
            return {}
        sample_size = min(len(self.buffer), max(1, int(self.batch_size)))
        if self.max_update_samples is not None:
            sample_size = min(sample_size, max(1, int(self.max_update_samples)))
        try:
            result = self.policy.update(
                sample_size,
                self.buffer,
                batch_size=self.batch_size,
                repeat=self.update_epochs,
                target_kl=self.target_kl,
            )
        except TypeError:
            try:
                result = self.policy.update(sample_size, self.buffer, self.batch_size, self.update_epochs)
            except TypeError:
                result = self.policy.update(sample_size, self.buffer)
        if hasattr(self.buffer, "reset"):
            try:
                self.buffer.reset()
            except Exception:
                pass
        elif hasattr(self.buffer, "clear"):
            try:
                self.buffer.clear()
            except Exception:
                pass
        return _normalize_update_metrics(result or {})

    def get_state_dict(self) -> Dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "config": {
                "node_order": list(self.node_order),
                "obs_dim": self.obs_dim,
                "num_actions": self.num_actions,
            },
        }

    def save(self, file_path: str) -> None:
        payload = self.get_state_dict()
        torch.save(payload,file_path)


def _normalize_update_metrics(metrics: dict) -> dict:
    normalized = {}
    for key, value in metrics.items():
        try:
            normalized[key] = float(value)
        except (TypeError, ValueError):
            if isinstance(value, (list, tuple)) and value:
                try:
                    normalized[key] = float(np.mean(value))
                except Exception:
                    normalized[key] = value
            else:
                normalized[key] = value
    return normalized


def _obs_to_tensor(obs: Dict[str, object], *, device: torch.device) -> Dict[str, torch.Tensor]:
    def _as_tensor(x, dtype):
        return torch.as_tensor(x, dtype=dtype, device=device)

    task_embs = _as_tensor(obs["task_embs"], torch.float32)
    node_feats = _as_tensor(obs["node_feats"], torch.float32)
    task_mask = _as_tensor(obs["task_mask"], torch.bool)
    task_index = _as_tensor(obs["task_index"], torch.long)
    action_mask = _as_tensor(obs["action_mask"], torch.bool)

    # 保证所有 tensor 都在目标 device 上
    task_embs = task_embs.to(device)
    node_feats = node_feats.to(device)
    task_mask = task_mask.to(device)
    task_index = task_index.to(device)
    action_mask = action_mask.to(device)

    if task_embs.ndim == 2:
        task_embs = task_embs.unsqueeze(0)
    if node_feats.ndim == 2:
        node_feats = node_feats.unsqueeze(0)
    if task_mask.ndim == 1:
        task_mask = task_mask.unsqueeze(0)
    if task_index.ndim == 0:
        task_index = task_index.unsqueeze(0)
    if action_mask.ndim == 1:
        action_mask = action_mask.unsqueeze(0)

    return {
        "task_embs": task_embs,
        "node_feats": node_feats,
        "task_mask": task_mask,
        "task_index": task_index,
        "action_mask": action_mask,
    }


def _extract_transformer_obs(obs):
    if isinstance(obs, Batch):
        task_embs = getattr(obs, "task_embs", None)
        node_feats = getattr(obs, "node_feats", None)
        task_mask = getattr(obs, "task_mask", None)
        task_index = getattr(obs, "task_index", None)
        action_mask = getattr(obs, "action_mask", None)
    elif isinstance(obs, dict):
        task_embs = obs.get("task_embs")
        node_feats = obs.get("node_feats")
        task_mask = obs.get("task_mask")
        task_index = obs.get("task_index")
        action_mask = obs.get("action_mask")
    else:
        raise TypeError("obs must be Batch or dict for transformer policy")

    device = task_embs.device if isinstance(task_embs, torch.Tensor) else None

    def _to_tensor(x, dtype):
        if isinstance(x, torch.Tensor):
            return x
        if device is None:
            return torch.as_tensor(x, dtype=dtype)
        return torch.as_tensor(x, dtype=dtype, device=device)

    task_embs = _to_tensor(task_embs, torch.float32)
    node_feats = _to_tensor(node_feats, torch.float32)
    task_mask = _to_tensor(task_mask, torch.bool)
    task_index = _to_tensor(task_index, torch.long)
    action_mask = _to_tensor(action_mask, torch.bool)

    if task_embs.ndim == 2:
        task_embs = task_embs.unsqueeze(0)
    if node_feats.ndim == 2:
        node_feats = node_feats.unsqueeze(0)
    if task_mask.ndim == 1:
        task_mask = task_mask.unsqueeze(0)
    if task_index.ndim == 0:
        task_index = task_index.unsqueeze(0)
    if action_mask.ndim == 1:
        action_mask = action_mask.unsqueeze(0)

    return task_embs, node_feats, task_mask, task_index, action_mask
