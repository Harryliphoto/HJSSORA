from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from gymnasium import spaces
from tianshou.data import Batch, ReplayBuffer
from tianshou.exploration import GaussianNoise
from tianshou.policy import DQNPolicy, TD3Policy

from core.GlobalParameter import GlobalParameter


def _load_local_module(module_name: str, file_name: str):
    module_path = Path(__file__).resolve().with_name(file_name)
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create import spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


try:
    from policies.DAG.fedora_offload_network import FedoraOffloadQNetwork
    from policies.DAG.fedora_resource_network import (
        FedoraResourceActor,
        FedoraResourceCritic,
        build_resource_obs_vector,
        normalize_resource_allocations,
    )
except Exception:
    _fedora_offload_module = _load_local_module("_raycloudsim_fedora_offload_network", "fedora_offload_network.py")
    _fedora_resource_module = _load_local_module("_raycloudsim_fedora_resource_network", "fedora_resource_network.py")
    FedoraOffloadQNetwork = _fedora_offload_module.FedoraOffloadQNetwork
    FedoraResourceActor = _fedora_resource_module.FedoraResourceActor
    FedoraResourceCritic = _fedora_resource_module.FedoraResourceCritic
    build_resource_obs_vector = _fedora_resource_module.build_resource_obs_vector
    normalize_resource_allocations = _fedora_resource_module.normalize_resource_allocations


@dataclass
class FedoraTaskDecision:
    action: int
    offload_obs: Dict[str, np.ndarray]
    mask: List[int]
    resource_obs: np.ndarray
    resource_action: float
    cpu_freq: float


@dataclass
class FedoraOffloadDecision:
    action: int
    offload_obs: Dict[str, np.ndarray]
    mask: List[int]


@dataclass
class FedoraResourceDecision:
    resource_obs: np.ndarray
    resource_action: float
    cpu_freq: float


class FedoraHybridAgent:
    def __init__(
        self,
        *,
        scenario,
        node_order: Sequence[str],
        task_embedding_dim: Optional[int] = None,
        model_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        q_heads: int = 4,
        max_tasks_per_slot: int = 128,
        offload_lr: float = 2e-4,
        offload_batch_size: int = 64,
        offload_min_update_size: int = 64,
        offload_buffer_size: int = 20000,
        offload_target_update_freq: int = 160,
        resource_lr: float = 5e-6,
        resource_batch_size: int = 64,
        resource_min_update_size: int = 64,
        resource_buffer_size: int = 20000,
        gamma: float = 0.99,
        tau: float = 0.001,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        update_actor_freq: int = 6,
        reward_clip: Optional[Tuple[float, float]] = (-5.0, 2.0),
        deterministic: bool = False,
        offload_eps_start: float = 0.90,
        offload_eps_end: float = 0.55,
        offload_eps_decay: int = 1500,
        offload_random_mix: float = 0.70,
        resource_exploration_sigma: float = 0.70,
        resource_equal_mix: float = 0.0,
        early_episode_warmup: int = 12,
        early_offload_eps_bonus: float = 0.08,
        early_offload_random_bonus: float = 0.10,
        early_offload_bad_action_bonus: float = 0.22,
        early_resource_equal_bonus: float = 0.0,
        early_resource_sigma_bonus: float = 0.08,
        early_cpu_scale_start: float = 1.0,
        device: Optional[str] = None,
    ) -> None:
        self.scenario = scenario
        self.node_order = list(node_order)
        self.num_actions = len(self.node_order)
        self.max_tasks_per_slot = int(max_tasks_per_slot)
        self.reward_clip = reward_clip
        self.deterministic = bool(deterministic)
        self.offload_batch_size = int(offload_batch_size)
        self.offload_min_update_size = int(offload_min_update_size)
        self.resource_batch_size = int(resource_batch_size)
        self.resource_min_update_size = int(resource_min_update_size)
        self.offload_eps_start = float(offload_eps_start)
        self.offload_eps_end = float(offload_eps_end)
        self.offload_eps_decay = max(1, int(offload_eps_decay))
        self.offload_random_mix = float(np.clip(offload_random_mix, 0.0, 1.0))
        self.resource_exploration_sigma = float(resource_exploration_sigma)
        self.resource_equal_mix = float(np.clip(resource_equal_mix, 0.0, 1.0))
        self.early_episode_warmup = max(0, int(early_episode_warmup))
        self.early_offload_eps_bonus = max(0.0, float(early_offload_eps_bonus))
        self.early_offload_random_bonus = max(0.0, float(early_offload_random_bonus))
        self.early_offload_bad_action_bonus = max(0.0, float(early_offload_bad_action_bonus))
        self.early_resource_equal_bonus = max(0.0, float(early_resource_equal_bonus))
        self.early_resource_sigma_bonus = max(0.0, float(early_resource_sigma_bonus))
        self.early_cpu_scale_start = float(np.clip(early_cpu_scale_start, 0.1, 1.0))
        self._episodes = 0

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if task_embedding_dim is None:
            task_embedding_dim = int(GlobalParameter.get_gat_embedding_dim())
        self.task_embedding_dim = int(task_embedding_dim)
        self.task_scalar_dim = 6
        self.task_feature_dim = self.task_embedding_dim + self.task_scalar_dim
        self.node_feature_dim = 8
        self.resource_obs_dim = (
            self.task_feature_dim
            + self.node_feature_dim
            + self.num_actions * self.node_feature_dim
            + self.num_actions
            + 2
        )

        self.offload_model = FedoraOffloadQNetwork(
            task_dim=self.task_feature_dim,
            node_dim=self.node_feature_dim,
            model_dim=int(model_dim),
            num_actions=self.num_actions,
            max_tasks=self.max_tasks_per_slot,
            num_heads=int(num_heads),
            num_layers=int(num_layers),
            dropout=float(dropout),
            q_heads=int(q_heads),
        ).to(self.device)
        offload_optim = torch.optim.Adam(self.offload_model.parameters(), lr=float(offload_lr))
        self.offload_policy = DQNPolicy(
            model=self.offload_model,
            optim=offload_optim,
            discount_factor=float(gamma),
            estimation_step=1,
            target_update_freq=int(offload_target_update_freq),
            reward_normalization=False,
            is_double=True,
            action_space=spaces.Discrete(self.num_actions),
        )

        self.resource_actor = FedoraResourceActor(self.resource_obs_dim, int(model_dim)).to(self.device)
        self.resource_actor_optim = torch.optim.Adam(self.resource_actor.parameters(), lr=float(resource_lr))
        self.resource_critic1 = FedoraResourceCritic(self.resource_obs_dim, 1, int(model_dim)).to(self.device)
        self.resource_critic1_optim = torch.optim.Adam(self.resource_critic1.parameters(), lr=float(resource_lr))
        self.resource_critic2 = FedoraResourceCritic(self.resource_obs_dim, 1, int(model_dim)).to(self.device)
        self.resource_critic2_optim = torch.optim.Adam(self.resource_critic2.parameters(), lr=float(resource_lr))
        self.resource_policy = TD3Policy(
            actor=self.resource_actor,
            actor_optim=self.resource_actor_optim,
            critic1=self.resource_critic1,
            critic1_optim=self.resource_critic1_optim,
            critic2=self.resource_critic2,
            critic2_optim=self.resource_critic2_optim,
            tau=float(tau),
            gamma=float(gamma),
            exploration_noise=GaussianNoise(sigma=float(resource_exploration_sigma)),
            policy_noise=float(policy_noise),
            update_actor_freq=int(update_actor_freq),
            noise_clip=float(noise_clip),
            reward_normalization=False,
            action_space=spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
        )

        self.offload_buffer = ReplayBuffer(size=int(offload_buffer_size))
        self.resource_buffer = ReplayBuffer(size=int(resource_buffer_size))

    def reset_episode(self) -> None:
        return None

    def action_to_node_name(self, action: int) -> str:
        return self.node_order[int(action)]

    def _current_epsilon(self) -> float:
        if self.deterministic:
            return 0.0
        ratio = min(1.0, float(self._episodes) / float(self.offload_eps_decay))
        base_value = float(self.offload_eps_start + (self.offload_eps_end - self.offload_eps_start) * ratio)
        return float(np.clip(base_value + self._early_episode_strength() * self.early_offload_eps_bonus, 0.0, 1.0))

    def _early_episode_strength(self) -> float:
        if self.early_episode_warmup <= 0:
            return 0.0
        remaining = 1.0 - (float(self._episodes) / float(self.early_episode_warmup))
        return float(np.clip(remaining, 0.0, 1.0))

    def _effective_offload_random_mix(self) -> float:
        return float(np.clip(self.offload_random_mix + self._early_episode_strength() * self.early_offload_random_bonus, 0.0, 1.0))

    def _effective_offload_bad_action_mix(self) -> float:
        return float(np.clip(self._early_episode_strength() * self.early_offload_bad_action_bonus, 0.0, 1.0))

    def _effective_resource_equal_mix(self) -> float:
        return float(np.clip(self.resource_equal_mix + self._early_episode_strength() * self.early_resource_equal_bonus, 0.0, 1.0))

    def _effective_resource_sigma(self) -> float:
        return float(max(0.0, self.resource_exploration_sigma + self._early_episode_strength() * self.early_resource_sigma_bonus))

    def _effective_cpu_scale(self) -> float:
        strength = self._early_episode_strength()
        return float(self.early_cpu_scale_start + (1.0 - self.early_cpu_scale_start) * (1.0 - strength))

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

    def _application_progress(self, task) -> Tuple[float, float]:
        app = getattr(task, "application", None)
        if app is None:
            return 0.0, 0.0
        total = len([key for key in app.tasks.keys() if str(key).lower() not in {"start", "exit"}])
        completed = len([key for key in getattr(app, "_completed", set()) if str(key).split(":")[-1].lower() not in {"start", "exit"}])
        if total <= 0:
            return 0.0, 0.0
        progress = float(completed) / float(total)
        remaining = float(max(0, total - completed)) / float(total)
        return progress, remaining

    def _task_features(self, task) -> np.ndarray:
        progress, remaining = self._application_progress(task)
        scalars = np.asarray(
            [
                float(np.log1p(float(getattr(task, "task_size", 0.0) or 0.0))),
                float(np.log1p(float(getattr(task, "cycles_per_bit", 0.0) or 0.0))),
                float(np.log1p(float(getattr(task, "trans_bit_rate", 0.0) or 0.0))),
                float(getattr(task, "ddl", 0.0) or 0.0) / 100.0,
                float(progress),
                float(remaining),
            ],
            dtype=np.float32,
        )
        return np.concatenate([self._task_embedding(task), scalars], axis=0).astype(np.float32, copy=False)

    def _node_features(self, available_node_capacities: Optional[Dict[int, float]] = None) -> np.ndarray:
        nodes = self.scenario.get_nodes()
        max_bandwidth = max((float(getattr(node, "bandwidth", 0.0) or 0.0) for node in nodes.values()), default=1.0)
        max_bandwidth = max(max_bandwidth, 1.0)
        result: List[List[float]] = []
        for action_idx, name in enumerate(self.node_order):
            node = nodes.get(name)
            if node is None:
                result.append([0.0] * self.node_feature_dim)
                continue
            max_cpu = float(getattr(node, "max_cpu_freq", 0.0) or 0.0)
            free_cpu = float(getattr(node, "free_cpu_freq", max_cpu) or 0.0)
            if available_node_capacities is not None:
                free_cpu = max(0.0, float(available_node_capacities.get(int(action_idx), free_cpu) or 0.0))
            free_ratio = float(np.clip(free_cpu / max(max_cpu, 1e-9), 0.0, 1.0)) if max_cpu > 0 else 0.0
            cpu_util = float(np.clip(1.0 - free_ratio, 0.0, 1.0))
            active_tasks = float(len(getattr(node, "active_tasks", [])))
            buffer_util = float(getattr(node, "buffer_utilization", lambda: 0.0)() or 0.0)
            queue_time = 0.0
            try:
                total_cycles = 0.0
                for queued_task in getattr(getattr(node, "task_buffer", None), "buffer", []):
                    total_cycles += float(queued_task.task_size) * float(queued_task.cycles_per_bit)
                queue_time = total_cycles / max(max_cpu, 1e-9) if max_cpu > 0 else 0.0
            except Exception:
                queue_time = 0.0
            cache_capacity = float(getattr(node, "service_cache_capacity", 0.0) or 0.0)
            used_cache = float(getattr(node, "used_service_cache", 0.0) or 0.0)
            cache_util = float(np.clip(used_cache / max(cache_capacity, 1e-9), 0.0, 1.0)) if cache_capacity > 0 else 0.0
            bandwidth_norm = float((float(getattr(node, "bandwidth", 0.0) or 0.0)) / max_bandwidth)
            is_cloud = 1.0 if bool(getattr(node, "is_cloud", False)) else 0.0
            result.append(
                [
                    free_ratio,
                    cpu_util,
                    float(np.log1p(active_tasks)),
                    float(queue_time),
                    buffer_util,
                    cache_util,
                    bandwidth_norm,
                    is_cloud,
                ]
            )
        return np.asarray(result, dtype=np.float32)

    def _estimate_tx_time(self, task, dst_name: str, env=None) -> float:
        if env is not None and hasattr(env, "estimate_task_transmission_time"):
            try:
                value = float(env.estimate_task_transmission_time(task, task.src_name, dst_name))
                if np.isfinite(value):
                    return value
            except Exception:
                pass
        rate = float(getattr(task, "trans_bit_rate", 0.0) or 0.0)
        if rate <= 0:
            return float("inf")
        return float(getattr(task, "task_size", 0.0) or 0.0) / rate

    def _make_action_mask(
        self,
        task,
        candidates: Sequence[str],
        env=None,
        available_node_capacities: Optional[Dict[int, float]] = None,
    ) -> np.ndarray:
        candidate_set = set(str(item) for item in candidates)
        mask = np.zeros((self.num_actions,), dtype=np.int8)
        for idx, node_name in enumerate(self.node_order):
            if node_name not in candidate_set:
                continue
            node = self.scenario.get_nodes().get(node_name)
            if node is None:
                continue
            if float(getattr(node, "max_cpu_freq", 0.0) or 0.0) <= 0:
                continue
            if available_node_capacities is not None and float(available_node_capacities.get(int(idx), 0.0) or 0.0) <= 0.0:
                continue
            tx_time = self._estimate_tx_time(task, node_name, env=env)
            if not np.isfinite(tx_time):
                continue
            mask[idx] = 1
        return mask

    def _build_slot_obs(
        self,
        *,
        tasks: Sequence,
        candidates_list: Sequence[Sequence[str]],
        env=None,
        available_node_capacities: Optional[Dict[int, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if len(tasks) > self.max_tasks_per_slot:
            raise ValueError(
                f"ready tasks ({len(tasks)}) exceed max_tasks_per_slot={self.max_tasks_per_slot}; increase slot capacity"
            )
        task_features = np.zeros((self.max_tasks_per_slot, self.task_feature_dim), dtype=np.float32)
        task_mask = np.zeros((self.max_tasks_per_slot,), dtype=np.int8)
        action_masks = np.zeros((self.max_tasks_per_slot, self.num_actions), dtype=np.int8)

        for idx, (task, candidates) in enumerate(zip(tasks, candidates_list)):
            task_features[idx] = self._task_features(task)
            task_mask[idx] = 1
            action_masks[idx] = self._make_action_mask(
                task,
                candidates,
                env=env,
                available_node_capacities=available_node_capacities,
            )

        node_features = self._node_features(available_node_capacities=available_node_capacities)
        return task_features, node_features, task_mask, action_masks

    def _select_discrete_actions(
        self,
        *,
        task_features: np.ndarray,
        node_features: np.ndarray,
        task_mask: np.ndarray,
        action_masks: np.ndarray,
        task_count: int,
        deterministic: bool,
    ) -> np.ndarray:
        if task_count <= 0:
            return np.zeros((0,), dtype=np.int64)
        task_indices = np.arange(task_count, dtype=np.int64)
        with torch.no_grad():
            q_values = self.offload_model.q_values_from_slot(
                task_features=task_features,
                node_features=node_features,
                task_mask=task_mask,
                task_indices=task_indices,
                device=self.device,
            )
        mask_tensor = torch.as_tensor(action_masks[:task_count], dtype=torch.bool, device=q_values.device)
        q_values = q_values.masked_fill(~mask_tensor, -1e9)
        greedy_actions = q_values.argmax(dim=-1).detach().cpu().numpy().astype(np.int64)
        if deterministic:
            return greedy_actions

        epsilon = self._current_epsilon()
        chosen = greedy_actions.copy()
        for idx in range(task_count):
            valid = np.flatnonzero(action_masks[idx] > 0)
            if len(valid) == 0:
                continue
            if np.random.random() < self._effective_offload_bad_action_mix():
                chosen[idx] = self._pick_degraded_offload_action(valid, node_features)
            elif np.random.random() < epsilon or np.random.random() < self._effective_offload_random_mix():
                chosen[idx] = int(np.random.choice(valid))
        return chosen

    def _pick_degraded_offload_action(self, valid_actions: np.ndarray, node_features: np.ndarray) -> int:
        if len(valid_actions) == 1:
            return int(valid_actions[0])
        valid_actions = np.asarray(valid_actions, dtype=np.int64)
        candidate_features = np.asarray(node_features[valid_actions], dtype=np.float32)
        cpu_util = candidate_features[:, 1]
        active_tasks = candidate_features[:, 2]
        queue_time = candidate_features[:, 3]
        buffer_util = candidate_features[:, 4]
        bandwidth_norm = candidate_features[:, 6]
        is_cloud = candidate_features[:, 7]
        badness = (
            0.30 * cpu_util
            + 0.20 * active_tasks
            + 0.25 * queue_time
            + 0.15 * buffer_util
            + 0.08 * (1.0 - bandwidth_norm)
            + 0.02 * is_cloud
        )
        worst_index = int(np.argmax(badness))
        return int(valid_actions[worst_index])

    def _blend_with_equal_resource_allocations(
        self,
        *,
        allocations: Dict[str, float],
        assigned_actions: Sequence[int],
        task_ids: Sequence[str],
        node_capacities: Dict[int, float],
    ) -> Dict[str, float]:
        mix = self._effective_resource_equal_mix()
        if mix <= 0.0:
            return allocations

        blended = dict(allocations)
        grouped_task_ids: Dict[int, List[str]] = {}
        for task_id, assigned_action in zip(task_ids, assigned_actions):
            grouped_task_ids.setdefault(int(assigned_action), []).append(str(task_id))

        for action_idx, grouped_ids in grouped_task_ids.items():
            capacity = max(0.0, float(node_capacities.get(int(action_idx), 0.0) or 0.0))
            if capacity <= 0.0 or not grouped_ids:
                for task_id in grouped_ids:
                    blended[task_id] = 0.0
                continue

            equal_share = capacity / float(len(grouped_ids))
            for task_id in grouped_ids:
                base_allocation = float(allocations.get(task_id, 0.0) or 0.0)
                blended[task_id] = float((1.0 - mix) * base_allocation + mix * equal_share)
        return blended

    def _build_resource_obs_for_task(
        self,
        *,
        task_feature: np.ndarray,
        node_features: np.ndarray,
        assigned_action: int,
        tx_time: float,
        ready_task_count: int,
    ) -> np.ndarray:
        selected_node_feature = node_features[int(assigned_action)]
        return build_resource_obs_vector(
            task_feature=task_feature,
            selected_node_feature=selected_node_feature,
            all_node_features=node_features,
            assigned_action=int(assigned_action),
            num_actions=self.num_actions,
            tx_time=float(tx_time),
            ready_task_count=int(ready_task_count),
            max_tasks_per_slot=self.max_tasks_per_slot,
        )

    def _select_resource_actions(
        self,
        *,
        task_ids: Sequence[str],
        task_features: np.ndarray,
        node_features: np.ndarray,
        assigned_actions: np.ndarray,
        tasks: Sequence,
        env=None,
        deterministic: bool,
        available_node_capacities: Optional[Dict[int, float]] = None,
        tx_time_overrides: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, Dict[str, float], List[np.ndarray]]:
        if len(task_ids) == 0:
            return np.zeros((0,), dtype=np.float32), {}, []

        resource_obs_list: List[np.ndarray] = []
        for idx, task in enumerate(tasks):
            task_id = str(task_ids[idx])
            if tx_time_overrides is not None and task_id in tx_time_overrides:
                tx_time = float(tx_time_overrides[task_id])
            else:
                tx_time = self._estimate_tx_time(task, self.node_order[int(assigned_actions[idx])], env=env)
            resource_obs_list.append(
                self._build_resource_obs_for_task(
                    task_feature=task_features[idx],
                    node_features=node_features,
                    assigned_action=int(assigned_actions[idx]),
                    tx_time=float(tx_time),
                    ready_task_count=len(task_ids),
                )
            )

        obs_array = np.asarray(resource_obs_list, dtype=np.float32)
        if deterministic:
            with torch.no_grad():
                action_batch = self.resource_actor(torch.as_tensor(obs_array, dtype=torch.float32, device=self.device))[0]
            raw_actions = action_batch.detach().cpu().numpy().reshape(-1)
        else:
            action_batch = self.resource_policy(Batch(obs=obs_array, info=Batch()))
            raw_act = action_batch.act
            if isinstance(raw_act, torch.Tensor):
                raw_actions = raw_act.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
            else:
                raw_actions = np.asarray(raw_act, dtype=np.float32).reshape(-1)
            effective_sigma = self._effective_resource_sigma()
            if effective_sigma > 0:
                raw_actions = raw_actions + np.random.normal(0.0, effective_sigma, size=raw_actions.shape)
        raw_actions = np.clip(raw_actions, -1.0, 1.0)

        node_capacities: Dict[int, float] = {}
        nodes = self.scenario.get_nodes()
        for action_idx, node_name in enumerate(self.node_order):
            node = nodes.get(node_name)
            if node is None:
                node_capacities[action_idx] = 0.0
                continue
            if available_node_capacities is not None:
                node_capacities[action_idx] = max(0.0, float(available_node_capacities.get(action_idx, 0.0) or 0.0))
            else:
                node_capacities[action_idx] = max(0.0, float(getattr(node, "free_cpu_freq", 0.0) or 0.0))
        allocations, _ = normalize_resource_allocations(
            actions=raw_actions,
            assigned_actions=assigned_actions,
            task_ids=task_ids,
            node_capacities=node_capacities,
        )
        allocations = self._blend_with_equal_resource_allocations(
            allocations=allocations,
            assigned_actions=assigned_actions,
            task_ids=task_ids,
            node_capacities=node_capacities,
        )
        cpu_scale = self._effective_cpu_scale()
        if cpu_scale < 1.0:
            allocations = {
                str(task_id): float(max(0.0, allocation) * cpu_scale)
                for task_id, allocation in allocations.items()
            }
        return raw_actions, allocations, resource_obs_list

    def select_offload_actions(
        self,
        tasks: Sequence,
        candidates_list: Sequence[Sequence[str]],
        env=None,
        deterministic: Optional[bool] = None,
        available_node_capacities: Optional[Dict[int, float]] = None,
    ) -> List[FedoraOffloadDecision]:
        if not tasks:
            return []
        deterministic = self.deterministic if deterministic is None else bool(deterministic)
        task_features, node_features, task_mask, action_masks = self._build_slot_obs(
            tasks=tasks,
            candidates_list=candidates_list,
            env=env,
            available_node_capacities=available_node_capacities,
        )
        task_count = len(tasks)
        discrete_actions = self._select_discrete_actions(
            task_features=task_features,
            node_features=node_features,
            task_mask=task_mask,
            action_masks=action_masks,
            task_count=task_count,
            deterministic=deterministic,
        )

        decisions: List[FedoraOffloadDecision] = []
        for idx in range(task_count):
            decisions.append(
                FedoraOffloadDecision(
                    action=int(discrete_actions[idx]),
                    offload_obs={
                        "task_features": task_features,
                        "node_features": node_features,
                        "task_mask": task_mask,
                        "task_index": np.int64(idx),
                    },
                    mask=action_masks[idx].tolist(),
                )
            )
        return decisions

    def allocate_resources_for_node(
        self,
        *,
        node_name: str,
        tasks: Sequence,
        env=None,
        deterministic: Optional[bool] = None,
        total_node_capacity: Optional[float] = None,
        tx_time_overrides: Optional[Dict[str, float]] = None,
    ) -> Dict[str, FedoraResourceDecision]:
        if not tasks:
            return {}
        deterministic = self.deterministic if deterministic is None else bool(deterministic)
        try:
            assigned_action = int(self.node_order.index(str(node_name)))
        except ValueError as exc:
            raise KeyError(f"Unknown node_name for resource allocation: {node_name}") from exc

        task_ids = [str(getattr(task, "id", idx)) for idx, task in enumerate(tasks)]
        task_features = np.asarray([self._task_features(task) for task in tasks], dtype=np.float32)
        available_node_capacities = None
        if total_node_capacity is not None:
            available_node_capacities = {assigned_action: max(0.0, float(total_node_capacity))}
        node_features = self._node_features(available_node_capacities=available_node_capacities)
        assigned_actions = np.full((len(tasks),), assigned_action, dtype=np.int64)

        raw_resource_actions, cpu_allocations, resource_obs_list = self._select_resource_actions(
            task_ids=task_ids,
            task_features=task_features,
            node_features=node_features,
            assigned_actions=assigned_actions,
            tasks=tasks,
            env=env,
            deterministic=deterministic,
            available_node_capacities=available_node_capacities,
            tx_time_overrides=tx_time_overrides,
        )

        decisions: Dict[str, FedoraResourceDecision] = {}
        for idx, task_id in enumerate(task_ids):
            decisions[task_id] = FedoraResourceDecision(
                resource_obs=resource_obs_list[idx],
                resource_action=float(raw_resource_actions[idx]),
                cpu_freq=float(cpu_allocations.get(task_id, 0.0)),
            )
        return decisions

    def select_actions(
        self,
        tasks: Sequence,
        candidates_list: Sequence[Sequence[str]],
        env=None,
        deterministic: Optional[bool] = None,
        available_node_capacities: Optional[Dict[int, float]] = None,
    ):
        if not tasks:
            return []
        offload_decisions = self.select_offload_actions(
            tasks=tasks,
            candidates_list=candidates_list,
            env=env,
            deterministic=deterministic,
            available_node_capacities=available_node_capacities,
        )
        deterministic = self.deterministic if deterministic is None else bool(deterministic)
        task_count = len(tasks)
        task_features = np.asarray([self._task_features(task) for task in tasks], dtype=np.float32)
        node_features = self._node_features(available_node_capacities=available_node_capacities)
        discrete_actions = np.asarray([int(item.action) for item in offload_decisions], dtype=np.int64)
        task_ids = [str(getattr(task, "id", idx)) for idx, task in enumerate(tasks)]
        raw_resource_actions, cpu_allocations, resource_obs_list = self._select_resource_actions(
            task_ids=task_ids,
            task_features=task_features[:task_count],
            node_features=node_features,
            assigned_actions=discrete_actions,
            tasks=tasks,
            env=env,
            deterministic=deterministic,
            available_node_capacities=available_node_capacities,
        )

        decisions: List[FedoraTaskDecision] = []
        for idx, task in enumerate(tasks):
            offload_decision = offload_decisions[idx]
            decisions.append(
                FedoraTaskDecision(
                    action=int(discrete_actions[idx]),
                    offload_obs=offload_decision.offload_obs,
                    mask=offload_decision.mask,
                    resource_obs=resource_obs_list[idx],
                    resource_action=float(raw_resource_actions[idx]),
                    cpu_freq=float(cpu_allocations.get(str(task.id), 0.0)),
                )
            )
        return decisions

    def select_action(
        self,
        task,
        candidates: Sequence[str],
        env=None,
        deterministic: Optional[bool] = None,
        available_node_capacities: Optional[Dict[int, float]] = None,
    ):
        results = self.select_actions(
            [task],
            [candidates],
            env=env,
            deterministic=deterministic,
            available_node_capacities=available_node_capacities,
        )
        return results[0]

    def _clip_reward(self, reward: float) -> float:
        reward_value = float(reward)
        if self.reward_clip is None:
            return reward_value
        low, high = self.reward_clip
        return float(np.clip(reward_value, low, high))

    def _wrap_offload_obs(self, obs: Dict[str, np.ndarray], mask: Sequence[int]) -> Batch:
        return Batch(
            task_features=np.asarray(obs["task_features"], dtype=np.float32),
            node_features=np.asarray(obs["node_features"], dtype=np.float32),
            task_mask=np.asarray(obs["task_mask"], dtype=np.bool_),
            task_index=np.asarray(int(obs["task_index"]), dtype=np.int64),
            action_mask=np.asarray(mask, dtype=np.bool_),
        )

    def store_transition(
        self,
        *,
        obs: Dict[str, np.ndarray],
        action: int,
        reward: float,
        mask: Sequence[int],
        resource_obs: Optional[np.ndarray] = None,
        resource_action: Optional[float] = None,
        logp: Optional[float] = None,
        value: Optional[float] = None,
    ) -> None:
        del logp, value
        clipped_reward = self._clip_reward(float(reward))

        self.store_offload_transition(
            obs=obs,
            action=action,
            reward=clipped_reward,
            mask=mask,
        )

        if resource_obs is not None and resource_action is not None:
            self.store_resource_transition(
                resource_obs=resource_obs,
                resource_action=resource_action,
                reward=clipped_reward,
            )

    def store_offload_transition(
        self,
        *,
        obs: Dict[str, np.ndarray],
        action: int,
        reward: float,
        mask: Sequence[int],
    ) -> None:
        clipped_reward = self._clip_reward(float(reward))
        offload_obs = self._wrap_offload_obs(obs, mask)
        offload_batch = Batch(
            obs=offload_obs,
            act=int(action),
            rew=float(clipped_reward),
            terminated=True,
            truncated=False,
            done=True,
            obs_next=offload_obs,
            info={},
        )
        self.offload_buffer.add(offload_batch)

    def store_resource_transition(
        self,
        *,
        resource_obs: np.ndarray,
        resource_action: float,
        reward: float,
    ) -> None:
        clipped_reward = self._clip_reward(float(reward))
        resource_batch = Batch(
            obs=np.asarray(resource_obs, dtype=np.float32),
            act=np.asarray([float(resource_action)], dtype=np.float32),
            rew=float(clipped_reward),
            terminated=True,
            truncated=False,
            done=True,
            obs_next=np.asarray(resource_obs, dtype=np.float32),
            info={},
        )
        self.resource_buffer.add(resource_batch)

    def finish_episode(self, terminal_reward: float) -> None:
        del terminal_reward
        self._episodes += 1

    def update(self) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        if len(self.offload_buffer) >= self.offload_min_update_size:
            result = self.offload_policy.update(min(len(self.offload_buffer), self.offload_batch_size), self.offload_buffer)
            for key, value in (result or {}).items():
                try:
                    metrics[f"offload_{key}"] = float(value)
                except Exception:
                    continue
        if len(self.resource_buffer) >= self.resource_min_update_size:
            result = self.resource_policy.update(min(len(self.resource_buffer), self.resource_batch_size), self.resource_buffer)
            for key, value in (result or {}).items():
                try:
                    metrics[f"resource_{key}"] = float(value)
                except Exception:
                    continue
        return metrics

    def save(self, file_path: str) -> None:
        payload = {
            "offload_model": self.offload_model.state_dict(),
            "resource_actor": self.resource_actor.state_dict(),
            "resource_critic1": self.resource_critic1.state_dict(),
            "resource_critic2": self.resource_critic2.state_dict(),
            "episodes": int(self._episodes),
            "node_order": list(self.node_order),
            "task_feature_dim": int(self.task_feature_dim),
            "node_feature_dim": int(self.node_feature_dim),
        }
        torch.save(payload, file_path)
