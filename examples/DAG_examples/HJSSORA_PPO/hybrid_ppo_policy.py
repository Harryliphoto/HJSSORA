from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.GlobalParameter import GlobalParameter


@dataclass
class _EpisodeTransition:
    obs: Dict[str, object]
    action_node: int
    action_cpu_ratio: float
    reward: float
    logp: float
    value: float
    mask: List[int]


@dataclass
class _TrainSample:
    obs: Dict[str, object]
    action_node: int
    action_cpu_ratio: float
    old_logp: float
    advantage: float
    return_value: float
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
        task_feats: torch.Tensor,
        node_feats: torch.Tensor,
        task_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, task_len, _ = task_feats.shape
        _, node_len, _ = node_feats.shape

        task_proj = self.task_proj(task_feats)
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


class _HybridActor(nn.Module):
    def __init__(
        self,
        backbone: _TransformerBackbone,
        *,
        node_feat_dim: int,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.scale = float(backbone.model_dim) ** 0.5
        self.cpu_head = nn.Sequential(
            nn.Linear(int(backbone.model_dim) * 2 + int(node_feat_dim), int(backbone.model_dim)),
            nn.Tanh(),
            nn.Linear(int(backbone.model_dim), int(backbone.model_dim) // 2),
            nn.Tanh(),
            nn.Linear(int(backbone.model_dim) // 2, 2),
        )

    def forward(self, obs, state=None, info=None):
        task_feats, node_feats, task_mask, task_index, action_mask = _extract_obs(obs)
        out, _ = self.backbone(task_feats=task_feats, node_feats=node_feats, task_mask=task_mask)
        task_out = out[:, : self.backbone.max_tasks, :]
        node_out = out[:, self.backbone.max_tasks :, :]

        batch_indices = torch.arange(task_out.shape[0], device=task_out.device)
        task_vec = task_out[batch_indices, task_index]
        logits = torch.einsum("bd,bnd->bn", task_vec, node_out) / self.scale
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask.bool(), -1e9)
        return logits, state

    def cpu_distribution_params(
        self,
        *,
        task_vec: torch.Tensor,
        node_ctx: torch.Tensor,
        node_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cpu_input = torch.cat([task_vec, node_ctx, node_feat], dim=-1)
        raw_params = self.cpu_head(cpu_input)
        alpha = F.softplus(raw_params[..., 0]) + 1.0
        beta = F.softplus(raw_params[..., 1]) + 1.0
        alpha = torch.nan_to_num(alpha, nan=2.0, posinf=50.0, neginf=1.0)
        beta = torch.nan_to_num(beta, nan=2.0, posinf=50.0, neginf=1.0)
        return alpha.clamp(min=1.0, max=50.0), beta.clamp(min=1.0, max=50.0)


class _Critic(nn.Module):
    def __init__(self, backbone: _TransformerBackbone):
        super().__init__()
        self.backbone = backbone
        self.value_head = nn.Linear(int(backbone.model_dim), 1)

    def forward(self, obs, state=None, info=None):
        task_feats, node_feats, task_mask, task_index, _ = _extract_obs(obs)
        out, _ = self.backbone(task_feats=task_feats, node_feats=node_feats, task_mask=task_mask)
        task_out = out[:, : self.backbone.max_tasks, :]
        batch_indices = torch.arange(task_out.shape[0], device=task_out.device)
        task_vec = task_out[batch_indices, task_index]
        value = self.value_head(task_vec)
        return value.squeeze(-1)


class HybridPPOOffloadingPolicy:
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
        cpu_ratio_min: float = 0.05,
        cpu_ratio_max: float = 1.0,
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
        self.max_grad_norm = float(max_grad_norm)
        self.clip_ratio = float(clip_ratio)
        self.ent_coef = float(ent_coef)
        self.vf_coef = float(vf_coef)
        self.max_tasks_per_slot = int(max_tasks_per_slot)

        self.cpu_ratio_min = float(cpu_ratio_min)
        self.cpu_ratio_max = float(cpu_ratio_max)
        if self.cpu_ratio_max <= self.cpu_ratio_min:
            raise ValueError("cpu_ratio_max must be greater than cpu_ratio_min")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if task_embedding_dim is None:
            task_embedding_dim = int(GlobalParameter.get_gat_embedding_dim())
        self.task_embedding_dim = int(task_embedding_dim)
        self.task_scalar_dim = 4
        self.task_feat_dim = self.task_embedding_dim + self.task_scalar_dim
        self.node_feat_dim = 6
        self.model_dim = int(model_dim)
        self.global_max_cpu = self._compute_global_max_cpu()

        self.actor_backbone = _TransformerBackbone(
            task_dim=self.task_feat_dim,
            node_dim=self.node_feat_dim,
            model_dim=self.model_dim,
            num_heads=int(num_heads),
            num_layers=int(num_layers),
            dropout=float(dropout),
            max_tasks=self.max_tasks_per_slot,
            num_nodes=self.num_actions,
        ).to(self.device)
        self.critic_backbone = _TransformerBackbone(
            task_dim=self.task_feat_dim,
            node_dim=self.node_feat_dim,
            model_dim=self.model_dim,
            num_heads=int(num_heads),
            num_layers=int(num_layers),
            dropout=float(dropout),
            max_tasks=self.max_tasks_per_slot,
            num_nodes=self.num_actions,
        ).to(self.device)
        self.actor = _HybridActor(self.actor_backbone, node_feat_dim=self.node_feat_dim).to(self.device)
        self.critic = _Critic(self.critic_backbone).to(self.device)

        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=float(lr),
        )

        self._episode_transitions: List[_EpisodeTransition] = []
        self._train_samples: Deque[_TrainSample] = deque(maxlen=int(buffer_size))

    def reset_episode(self) -> None:
        self._episode_transitions = []

    def action_to_node_name(self, action: int) -> str:
        return self.node_order[int(action)]

    def _compute_global_max_cpu(self) -> float:
        nodes = getattr(self.scenario, "get_nodes", lambda: {})()
        max_cpu = max(
            (float(getattr(node, "max_cpu_freq", getattr(node, "cpu_frequency", 0.0)) or 0.0) for node in nodes.values()),
            default=1.0,
        )
        return max(float(max_cpu), 1.0)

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

    def _task_scalar_features(self, task) -> np.ndarray:
        task_size = max(float(getattr(task, "task_size", 0.0) or 0.0), 0.0)
        cycles_per_bit = max(float(getattr(task, "cycles_per_bit", 0.0) or 0.0), 0.0)
        total_cycles = task_size * cycles_per_bit
        fastest_exec_time = total_cycles / self.global_max_cpu if self.global_max_cpu > 0 else 0.0
        ddl = float(getattr(task, "ddl", -1.0) or -1.0)
        if ddl <= 0:
            ddl = max(fastest_exec_time, 1.0)
        deadline_pressure = fastest_exec_time / max(ddl, 1e-9)
        return np.asarray(
            [
                float(np.clip(np.log1p(task_size) / 20.0, 0.0, 1.0)),
                float(np.clip(np.log1p(cycles_per_bit) / 20.0, 0.0, 1.0)),
                float(np.clip(fastest_exec_time / 10.0, 0.0, 1.0)),
                float(np.clip(deadline_pressure / 4.0, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )

    def _task_features(self, task) -> np.ndarray:
        return np.concatenate([self._task_embedding(task), self._task_scalar_features(task)], axis=0).astype(np.float32)

    def _explicit_fixed_load_ratio(self, node) -> float:
        max_cpu = max(float(getattr(node, "max_cpu_freq", 0.0) or 0.0), 1e-9)
        total = 0.0
        for task in list(getattr(node, "active_tasks", [])):
            if bool(getattr(task, "_external_cpu_allocation", False)):
                total += max(0.0, float(getattr(task, "requested_cpu_freq", 0.0) or 0.0))
        return float(np.clip(total / max_cpu, 0.0, 4.0))

    def _node_features(self) -> np.ndarray:
        nodes = self.scenario.get_nodes()
        feats: List[List[float]] = []
        for name in self.node_order:
            node = nodes.get(name)
            if node is None:
                feats.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                continue
            max_cpu = float(getattr(node, "max_cpu_freq", getattr(node, "cpu_frequency", 0.0)) or 0.0)
            free_cpu = float(getattr(node, "free_cpu_freq", max_cpu) or 0.0)
            if max_cpu <= 0:
                feats.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                continue
            free_cpu_ratio = float(np.clip(free_cpu / max_cpu, 0.0, 1.0))
            cpu_util_ratio = float(np.clip(1.0 - free_cpu_ratio, 0.0, 1.0))
            max_cpu_ratio = float(np.clip(max_cpu / self.global_max_cpu, 0.0, 1.0))
            active_tasks = int(len(getattr(node, "active_tasks", [])))
            active_tasks_norm = float(np.clip(np.log1p(active_tasks) / np.log(33.0), 0.0, 1.0))
            fixed_load_ratio = self._explicit_fixed_load_ratio(node)
            projected_share_if_assigned = float(np.clip(free_cpu / max(float(active_tasks + 1), 1.0) / max_cpu, 0.0, 1.0))
            feats.append(
                [
                    free_cpu_ratio,
                    cpu_util_ratio,
                    max_cpu_ratio,
                    active_tasks_norm,
                    fixed_load_ratio,
                    projected_share_if_assigned,
                ]
            )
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

        task_feats = np.zeros((self.max_tasks_per_slot, self.task_feat_dim), dtype=np.float32)
        task_mask = np.zeros((self.max_tasks_per_slot,), dtype=np.int8)
        action_masks = np.zeros((self.max_tasks_per_slot, self.num_actions), dtype=np.int8)

        for idx, (task, candidates) in enumerate(zip(tasks, candidates_list)):
            task_feats[idx] = self._task_features(task)
            task_mask[idx] = 1
            action_masks[idx] = self._make_action_mask(candidates)

        node_feats = self._node_features()
        return task_feats, node_feats, task_mask, action_masks

    def _cpu_scale(self) -> float:
        return self.cpu_ratio_max - self.cpu_ratio_min

    def _encode_cpu_ratio(self, cpu_ratio: torch.Tensor) -> torch.Tensor:
        cpu_ratio = torch.nan_to_num(cpu_ratio, nan=0.5 * (self.cpu_ratio_min + self.cpu_ratio_max), posinf=self.cpu_ratio_max, neginf=self.cpu_ratio_min)
        raw = (cpu_ratio - self.cpu_ratio_min) / self._cpu_scale()
        return raw.clamp(1e-6, 1.0 - 1e-6)

    def _decode_cpu_ratio(self, raw_ratio: torch.Tensor) -> torch.Tensor:
        return self.cpu_ratio_min + self._cpu_scale() * raw_ratio.clamp(1e-6, 1.0 - 1e-6)

    def _forward_actor_batch(
        self,
        obs_batch: Dict[str, torch.Tensor],
        chosen_actions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        task_feats = obs_batch["task_feats"]
        node_feats = obs_batch["node_feats"]
        task_mask = obs_batch["task_mask"]
        task_index = obs_batch["task_index"]
        action_mask = obs_batch["action_mask"]

        out, _ = self.actor_backbone(task_feats=task_feats, node_feats=node_feats, task_mask=task_mask)
        task_out = out[:, : self.max_tasks_per_slot, :]
        node_out = out[:, self.max_tasks_per_slot :, :]

        batch_indices = torch.arange(task_out.shape[0], device=task_out.device)
        task_vec = task_out[batch_indices, task_index]
        logits = torch.einsum("bd,bnd->bn", task_vec, node_out) / (self.model_dim ** 0.5)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e6, neginf=-1e6)
        logits = logits.masked_fill(~action_mask.bool(), -1e9)

        if chosen_actions is None:
            dist_dis = torch.distributions.Categorical(logits=logits)
            if self.deterministic:
                chosen_actions = torch.argmax(dist_dis.probs, dim=-1)
            else:
                chosen_actions = dist_dis.sample()

        selected_node_ctx = node_out[batch_indices, chosen_actions]
        selected_node_feat = node_feats[batch_indices, chosen_actions]
        alpha, beta = self.actor.cpu_distribution_params(
            task_vec=task_vec,
            node_ctx=selected_node_ctx,
            node_feat=selected_node_feat,
        )
        return logits, chosen_actions, alpha, beta, task_vec, selected_node_ctx

    def _evaluate_actions(
        self,
        obs_batch: Dict[str, torch.Tensor],
        action_nodes: torch.Tensor,
        action_cpu_ratios: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, chosen_actions, alpha, beta, _, _ = self._forward_actor_batch(obs_batch, chosen_actions=action_nodes)
        dist_dis = torch.distributions.Categorical(logits=logits)
        raw_cpu_ratio = self._encode_cpu_ratio(action_cpu_ratios)
        dist_con = torch.distributions.Beta(alpha, beta)
        logp = dist_dis.log_prob(chosen_actions) + dist_con.log_prob(raw_cpu_ratio)
        entropy = dist_dis.entropy() + dist_con.entropy()
        values = self.critic(obs_batch)
        return logp, entropy, values, logits

    @torch.no_grad()
    def select_actions(self, tasks: Sequence, candidates_list: Sequence[Sequence[str]]):
        if not tasks:
            return []

        task_feats, node_feats, task_mask, action_masks = self._build_slot_obs(
            tasks=tasks,
            candidates_list=candidates_list,
        )

        task_count = len(tasks)
        obs_batch = {
            "task_feats": torch.tensor(np.repeat(task_feats[None, :, :], task_count, axis=0), device=self.device, dtype=torch.float32),
            "node_feats": torch.tensor(np.repeat(node_feats[None, :, :], task_count, axis=0), device=self.device, dtype=torch.float32),
            "task_mask": torch.tensor(np.repeat(task_mask[None, :], task_count, axis=0), device=self.device, dtype=torch.bool),
            "task_index": torch.arange(task_count, device=self.device, dtype=torch.long),
            "action_mask": torch.tensor(action_masks[:task_count], device=self.device, dtype=torch.bool),
        }

        logits, chosen_actions, alpha, beta, _, _ = self._forward_actor_batch(obs_batch)
        dist_dis = torch.distributions.Categorical(logits=logits)
        dist_con = torch.distributions.Beta(alpha, beta)

        if self.deterministic:
            raw_cpu_ratio = alpha / (alpha + beta)
        else:
            raw_cpu_ratio = dist_con.sample()
        raw_cpu_ratio = torch.nan_to_num(raw_cpu_ratio, nan=0.5, posinf=1.0, neginf=0.0)
        cpu_ratio = self._decode_cpu_ratio(raw_cpu_ratio)
        logp = dist_dis.log_prob(chosen_actions) + dist_con.log_prob(raw_cpu_ratio)
        values = self.critic(obs_batch)

        results = []
        for idx in range(task_count):
            obs = {
                "task_feats": task_feats,
                "node_feats": node_feats,
                "task_mask": task_mask,
                "task_index": int(idx),
                "action_mask": action_masks[idx],
            }
            action = np.asarray(
                [float(chosen_actions[idx].item()), float(cpu_ratio[idx].item())],
                dtype=np.float32,
            )
            results.append(
                (
                    action,
                    obs,
                    float(logp[idx].item()),
                    float(values[idx].item()),
                    action_masks[idx].tolist(),
                )
            )
        return results

    @torch.no_grad()
    def select_action(self, task, candidates: Sequence[str]):
        results = self.select_actions([task], [candidates])
        return results[0]

    def store_transition(
        self,
        *,
        obs: Dict[str, object],
        action: np.ndarray,
        logp: float,
        value: float,
        reward: float,
        mask: List[int],
    ) -> None:
        reward_value = float(reward)
        if self.reward_clip is not None:
            low, high = self.reward_clip
            reward_value = float(np.clip(reward_value, low, high))

        action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_arr.shape[0] != 2:
            raise ValueError("Hybrid action must contain [node_index, cpu_ratio]")

        self._episode_transitions.append(
            _EpisodeTransition(
                obs=obs,
                action_node=int(action_arr[0]),
                action_cpu_ratio=float(action_arr[1]),
                reward=reward_value,
                logp=float(logp),
                value=float(value),
                mask=list(mask),
            )
        )

    def finish_episode(self, terminal_reward: float) -> None:
        if not self._episode_transitions:
            return

        bonus = self.terminal_reward_scale * float(terminal_reward)
        bonus_per_transition = bonus / float(max(1, len(self._episode_transitions)))
        rewards = [float(t.reward) + bonus_per_transition for t in self._episode_transitions]

        if self.normalize_rewards and len(rewards) > 1:
            mean = float(np.mean(rewards))
            std = float(np.std(rewards))
            denom = std if std > 0 else self.reward_norm_eps
            rewards = [(r - mean) / (denom + self.reward_norm_eps) for r in rewards]

        returns = np.asarray(rewards, dtype=np.float32)
        values = np.asarray([float(t.value) for t in self._episode_transitions], dtype=np.float32)
        advantages = returns - values
        if len(advantages) > 1:
            adv_mean = float(np.mean(advantages))
            adv_std = float(np.std(advantages))
            advantages = (advantages - adv_mean) / (adv_std + self.reward_norm_eps)

        for transition, advantage, return_value in zip(self._episode_transitions, advantages, returns):
            self._train_samples.append(
                _TrainSample(
                    obs=transition.obs,
                    action_node=int(transition.action_node),
                    action_cpu_ratio=float(transition.action_cpu_ratio),
                    old_logp=float(transition.logp),
                    advantage=float(advantage),
                    return_value=float(return_value),
                    mask=list(transition.mask),
                )
            )
        self._episode_transitions = []

    def update(self) -> Dict[str, float]:
        train_size = len(self._train_samples)
        if train_size < self.min_update_size:
            return {}

        samples = list(self._train_samples)
        if self.max_update_samples is not None:
            sample_size = min(train_size, max(1, int(self.max_update_samples)))
            sample_indices = np.random.choice(train_size, size=sample_size, replace=False)
            samples = [samples[int(idx)] for idx in sample_indices]

        metrics = {
            "loss": 0.0,
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
        }
        update_steps = 0

        for _ in range(self.update_epochs):
            indices = np.random.permutation(len(samples))
            stop_early = False
            for start in range(0, len(indices), max(1, self.batch_size)):
                batch_indices = indices[start : start + max(1, self.batch_size)]
                batch_samples = [samples[int(idx)] for idx in batch_indices]
                obs_batch = _stack_obs(batch_samples, device=self.device)
                action_nodes = torch.tensor([item.action_node for item in batch_samples], device=self.device, dtype=torch.long)
                action_cpu_ratios = torch.tensor([item.action_cpu_ratio for item in batch_samples], device=self.device, dtype=torch.float32)
                old_logp = torch.tensor([item.old_logp for item in batch_samples], device=self.device, dtype=torch.float32)
                advantages = torch.tensor([item.advantage for item in batch_samples], device=self.device, dtype=torch.float32)
                returns = torch.tensor([item.return_value for item in batch_samples], device=self.device, dtype=torch.float32)

                new_logp, entropy, values, _ = self._evaluate_actions(obs_batch, action_nodes, action_cpu_ratios)
                ratio = torch.exp(new_logp - old_logp)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.smooth_l1_loss(values, returns)
                entropy_mean = entropy.mean()
                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy_mean

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()

                approx_kl = torch.mean(old_logp - new_logp).detach()
                metrics["loss"] += float(loss.item())
                metrics["policy_loss"] += float(policy_loss.item())
                metrics["value_loss"] += float(value_loss.item())
                metrics["entropy"] += float(entropy_mean.item())
                metrics["approx_kl"] += float(approx_kl.item())
                update_steps += 1

                if self.target_kl is not None and float(approx_kl.item()) > self.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        self._train_samples.clear()
        if update_steps <= 0:
            return {}
        return {key: value / float(update_steps) for key, value in metrics.items()}

    def get_state_dict(self) -> Dict[str, object]:
        return {
            "actor_backbone": self.actor_backbone.state_dict(),
            "critic_backbone": self.critic_backbone.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": {
                "node_order": list(self.node_order),
                "num_actions": int(self.num_actions),
                "task_embedding_dim": int(self.task_embedding_dim),
                "task_feat_dim": int(self.task_feat_dim),
                "node_feat_dim": int(self.node_feat_dim),
                "cpu_ratio_min": float(self.cpu_ratio_min),
                "cpu_ratio_max": float(self.cpu_ratio_max),
            },
        }

    def save(self, file_path: str) -> None:
        torch.save(self.get_state_dict(), file_path)


def _extract_obs(obs):
    if isinstance(obs, dict):
        task_feats = obs.get("task_feats")
        node_feats = obs.get("node_feats")
        task_mask = obs.get("task_mask")
        task_index = obs.get("task_index")
        action_mask = obs.get("action_mask")
    else:
        task_feats = getattr(obs, "task_feats", None)
        node_feats = getattr(obs, "node_feats", None)
        task_mask = getattr(obs, "task_mask", None)
        task_index = getattr(obs, "task_index", None)
        action_mask = getattr(obs, "action_mask", None)

    def _to_tensor(x, dtype):
        if isinstance(x, torch.Tensor):
            return x
        return torch.as_tensor(x, dtype=dtype)

    task_feats = _to_tensor(task_feats, torch.float32)
    node_feats = _to_tensor(node_feats, torch.float32)
    task_mask = _to_tensor(task_mask, torch.bool)
    task_index = _to_tensor(task_index, torch.long)
    action_mask = _to_tensor(action_mask, torch.bool)

    if task_feats.ndim == 2:
        task_feats = task_feats.unsqueeze(0)
    if node_feats.ndim == 2:
        node_feats = node_feats.unsqueeze(0)
    if task_mask.ndim == 1:
        task_mask = task_mask.unsqueeze(0)
    if task_index.ndim == 0:
        task_index = task_index.unsqueeze(0)
    if action_mask.ndim == 1:
        action_mask = action_mask.unsqueeze(0)

    return task_feats, node_feats, task_mask, task_index, action_mask


def _stack_obs(samples: Sequence[_TrainSample], *, device: torch.device) -> Dict[str, torch.Tensor]:
    task_feats = np.stack([np.asarray(sample.obs["task_feats"], dtype=np.float32) for sample in samples], axis=0)
    node_feats = np.stack([np.asarray(sample.obs["node_feats"], dtype=np.float32) for sample in samples], axis=0)
    task_mask = np.stack([np.asarray(sample.obs["task_mask"], dtype=np.bool_) for sample in samples], axis=0)
    task_index = np.asarray([int(sample.obs["task_index"]) for sample in samples], dtype=np.int64)
    action_mask = np.stack([np.asarray(sample.obs["action_mask"], dtype=np.bool_) for sample in samples], axis=0)

    return {
        "task_feats": torch.tensor(task_feats, device=device, dtype=torch.float32),
        "node_feats": torch.tensor(node_feats, device=device, dtype=torch.float32),
        "task_mask": torch.tensor(task_mask, device=device, dtype=torch.bool),
        "task_index": torch.tensor(task_index, device=device, dtype=torch.long),
        "action_mask": torch.tensor(action_mask, device=device, dtype=torch.bool),
    }
