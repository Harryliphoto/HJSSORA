"""DAG 卸载示例：随机卸载策略。

这个脚本演示“基于DAG依赖”的任务卸载:
- 使用 :class:`core.DAGGenerator.DAGGenerator` 生成一个DAG(Task + dependency edges)
- 将其转换为 :class:`core.task.Application`，利用 Task.allocate 内置的依赖检查
- 调度时只释放依赖满足的任务，并使用“随机策略”选择卸载目的节点
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import json

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from matplotlib import pyplot as plt

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.GlobalParameter import GlobalParameter  # noqa: E402
from core.env import Env  # noqa: E402
from core.task import Application, Task  # noqa: E402
from eval.metrics.metrics import AvgLatency  # noqa: E402
from examples.scenarios.scenario_5 import Scenario  # noqa: E402

# NOTE: service dependency encoding uses lazy torch imports,
# so importing this module is safe even when torch isn't available.
from examples.DAG_examples.service_dependency_encoding import (  # noqa: E402
    ServiceDependencySequenceEncoder,
    load_pretrained_service_dependency_gat_encoder,
)
from policies.DAG.d3qn_cache_policy import D3QNCachePolicy  # noqa: E402
VERBOSE = False


def _load_demo_random_policy_class():
    """加载 policies/demo/demo_random.py 里的 RandomPolicy,但不触发 policies/__init__.py。

    直接 import policies 会在本环境下间接导入 torch,可能因 shm.dll 缺失而失败。
    """
    policy_path = PROJECT_ROOT / "policies" / "demo" / "demo_random.py"
    if not policy_path.exists():
        raise FileNotFoundError(f"RandomPolicy source not found: {policy_path}")

    spec = importlib.util.spec_from_file_location("_raycloudsim_demo_random", str(policy_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create import spec for: {policy_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "RandomPolicy"):
        raise ImportError(f"RandomPolicy not found in: {policy_path}")
    return module.RandomPolicy

def _log(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)

def _is_special_task_id(task_id) -> bool:
    if not isinstance(task_id, str):
        return False
    # 兼容 namespaced id，例如 "app_0:Start"
    tail = task_id.strip().split(":")[-1]
    return tail.lower() in {"start", "exit"}


def _filter_task_info(task_info: Dict, *, exclude_special: bool = True) -> Dict:
    if not exclude_special:
        return dict(task_info)
    return {k: v for k, v in task_info.items() if not _is_special_task_id(k)}


def _reward_from_task_info(
    task_info: Sequence[float],
    task_energy_info: Sequence[float],
    *,
    ddl_ref: float,
    energy_ref: float,
) -> float:
    status = task_info[0]
    if status == 0:
        task_trans_time, task_wait_time, task_exe_time = task_info[1]
        total_time = task_trans_time + task_wait_time + task_exe_time
        task_energy = 0.0
        if len(task_energy_info) >= 3:
            task_energy = float(task_energy_info[2])
        weighted, _, _ = _normalized_weighted_latency_energy(
            avg_makespan=float(total_time),
            avg_energy=float(task_energy),
            ddl_ref=float(ddl_ref),
            energy_ref=float(energy_ref),
        )
        return -float(weighted) if math.isfinite(float(weighted)) else -1e3
    return -1e3


def _normalized_weighted_latency_energy(
    *,
    avg_makespan: float,
    avg_energy: float,
    ddl_ref: float,
    energy_ref: float,
    latency_clip: float = 50.0,
    energy_clip: float = 50.0,
) -> Tuple[float, float, float]:
    ddl_denom = max(float(ddl_ref), 1e-9)
    energy_denom = max(float(energy_ref), 1e-9)

    latency_norm = float(avg_makespan) / ddl_denom if math.isfinite(float(avg_makespan)) else float("nan")
    energy_norm = float(avg_energy) / energy_denom if math.isfinite(float(avg_energy)) else float("nan")

    if math.isfinite(latency_norm):
        latency_norm = min(latency_norm, float(latency_clip))
    if math.isfinite(energy_norm):
        energy_norm = min(energy_norm, float(energy_clip))

    if not math.isfinite(latency_norm) or not math.isfinite(energy_norm):
        return float("nan"), latency_norm, energy_norm

    weighted = float(GlobalParameter.OMEGA_1 * latency_norm + GlobalParameter.OMEGA_2 * energy_norm)
    return weighted, latency_norm, energy_norm


@dataclass
class PendingDDPGRecord:
    state: np.ndarray
    action_index: int
    action_vector: np.ndarray
    mask: List[int]


@dataclass
class DDPGReplayTransition:
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    mask: np.ndarray
    next_mask: np.ndarray
    done: bool


class DDPGActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class DDPGCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, action], dim=-1))


class DDPGOffloadingPolicy:
    """DDPG offloading policy with continuous actor scores and masked node selection."""

    def __init__(
        self,
        *,
        scenario: Scenario,
        node_order: Sequence[str],
        global_node_order: Optional[Sequence[str]] = None,
        state_feature_mode: str = "flat",
        task_embedding_dim: Optional[int] = None,
        hidden_dim: int = 256,
        actor_lr: float = 1e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,
        noise_std: float = 0.2,
        noise_min: float = 0.02,
        noise_decay: float = 0.995,
        batch_size: int = 64,
        memory_size: int = 10000,
        pending_load_penalty: float = 0.15,
        actor_update_delay: int = 2,
        deterministic: bool = False,
        device: Optional[Any] = None,
    ) -> None:
        self.scenario = scenario
        self.node_order = [str(x) for x in node_order]
        self.global_node_order = [str(x) for x in (global_node_order or node_order)]
        self.state_feature_mode = str(state_feature_mode or "flat").strip().lower()
        if self.state_feature_mode not in {"flat", "local_global"}:
            self.state_feature_mode = "flat"
        self.action_dim = len(self.node_order)
        self.deterministic = bool(deterministic)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.noise_std = float(noise_std)
        self.noise_min = float(noise_min)
        self.noise_decay = float(noise_decay)
        self.batch_size = int(batch_size)
        self.memory_size = int(memory_size)
        self.pending_load_penalty = max(0.0, float(pending_load_penalty))
        self.actor_update_delay = max(1, int(actor_update_delay))
        self.actor_softmax_temperature = 0.5
        self.device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if task_embedding_dim is None:
            try:
                task_embedding_dim = int(GlobalParameter.get_gat_embedding_dim())
            except Exception:
                task_embedding_dim = 16
        self.task_embedding_dim = int(task_embedding_dim)
        self.node_feat_dim = 4
        self.global_feat_dim = self.node_feat_dim if self.state_feature_mode == "local_global" else 0
        self.state_dim = self.task_embedding_dim + self.action_dim * self.node_feat_dim + self.global_feat_dim

        self.actor = DDPGActor(self.state_dim, self.action_dim, int(hidden_dim)).to(self.device)
        self.actor_target = DDPGActor(self.state_dim, self.action_dim, int(hidden_dim)).to(self.device)
        self.critic = DDPGCritic(self.state_dim, self.action_dim, int(hidden_dim)).to(self.device)
        self.critic_target = DDPGCritic(self.state_dim, self.action_dim, int(hidden_dim)).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=float(actor_lr))
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=float(critic_lr))
        self.replay_buffer: List[DDPGReplayTransition] = []
        self.replay_pos = 0
        self.learn_step_counter = 0
        self._episode_transitions: List[Tuple[np.ndarray, np.ndarray, float, np.ndarray]] = []

    def reset_episode(self) -> None:
        self._episode_transitions = []

    def action_to_node_name(self, action: int) -> str:
        return self.node_order[int(action)]

    def _task_embedding(self, task: Task) -> np.ndarray:
        emb = getattr(task, "_gat_embedding", None)
        if emb is None:
            return np.zeros(self.task_embedding_dim, dtype=np.float32)
        if isinstance(emb, torch.Tensor):
            emb = emb.detach().cpu().numpy()
        emb_arr = np.asarray(emb, dtype=np.float32).reshape(-1)
        if emb_arr.shape[0] >= self.task_embedding_dim:
            return emb_arr[: self.task_embedding_dim].astype(np.float32)
        padded = np.zeros(self.task_embedding_dim, dtype=np.float32)
        padded[: emb_arr.shape[0]] = emb_arr
        return padded

    def _node_features(self, pending_load: Optional[Mapping[str, int]] = None) -> np.ndarray:
        return self._node_features_for_order(self.node_order, pending_load)

    def _node_features_for_order(
        self,
        node_order: Sequence[str],
        pending_load: Optional[Mapping[str, int]] = None,
    ) -> np.ndarray:
        nodes = self.scenario.get_nodes()
        max_cpu_values = [float(getattr(node, "max_cpu_freq", 0.0) or 0.0) for node in nodes.values()]
        global_max_cpu = max(max_cpu_values, default=1.0) or 1.0
        pending_load = pending_load or {}
        features: List[List[float]] = []
        for node_name in node_order:
            node = nodes.get(node_name)
            if node is None:
                features.append([0.0, 0.0, 0.0, 0.0])
                continue
            max_cpu = float(getattr(node, "max_cpu_freq", 0.0) or 0.0)
            free_cpu = getattr(node, "free_cpu_freq", None)
            if free_cpu is None:
                free_cpu = getattr(node, "available_cpu", max_cpu)
            free_cpu = float(free_cpu or 0.0)
            active_tasks = len(getattr(node, "active_tasks", []) or []) + int(pending_load.get(str(node_name), 0))
            if max_cpu <= 0:
                features.append([0.0, 0.0, 0.0, float(np.log1p(active_tasks))])
                continue
            free_ratio = float(np.clip(free_cpu / max_cpu, 0.0, 1.0))
            projected_share = float((max_cpu / float(active_tasks + 1)) / global_max_cpu)
            features.append([
                free_ratio,
                float(1.0 - free_ratio),
                projected_share,
                float(np.log1p(active_tasks)),
            ])
        return np.asarray(features, dtype=np.float32)

    def _global_mean_node_features(self, pending_load: Optional[Mapping[str, int]] = None) -> np.ndarray:
        features = self._node_features_for_order(self.global_node_order, pending_load)
        if features.size == 0:
            return np.zeros(self.node_feat_dim, dtype=np.float32)
        return np.mean(features, axis=0).astype(np.float32)

    def _build_state(self, task: Task, pending_load: Optional[Mapping[str, int]] = None) -> np.ndarray:
        parts = [self._task_embedding(task), self._node_features(pending_load).reshape(-1)]
        if self.state_feature_mode == "local_global":
            parts.append(self._global_mean_node_features(pending_load))
        return np.concatenate(parts).astype(np.float32)

    def _make_action_mask(self, candidates: Sequence[str]) -> np.ndarray:
        candidate_set = {str(x) for x in candidates}
        return np.asarray([1.0 if node_name in candidate_set else 0.0 for node_name in self.node_order], dtype=np.float32)

    @staticmethod
    def _masked_action_tensor(actions: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        invalid_floor = torch.full_like(actions, -1.0e9)
        return torch.where(masks > 0.0, actions, invalid_floor)

    @staticmethod
    def _effective_masks(masks: torch.Tensor) -> torch.Tensor:
        has_valid_action = masks.sum(dim=-1, keepdim=True) > 0.0
        return torch.where(has_valid_action, masks, torch.ones_like(masks))

    def _masked_softmax_action_tensor(self, scores: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        effective_masks = self._effective_masks(masks)
        masked_scores = self._masked_action_tensor(scores, effective_masks)
        temperature = max(float(self.actor_softmax_temperature), 1e-6)
        probs = torch.softmax(masked_scores / temperature, dim=-1)
        return probs * effective_masks

    def _masked_argmax_action_tensor(self, scores: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        effective_masks = self._effective_masks(masks)
        masked_scores = self._masked_action_tensor(scores, effective_masks)
        action_index = torch.argmax(masked_scores, dim=-1, keepdim=True)
        return torch.zeros_like(scores).scatter_(1, action_index, 1.0)

    @torch.no_grad()
    def select_action(
        self,
        task: Task,
        candidates: Sequence[str],
        pending_load: Optional[Mapping[str, int]] = None,
    ) -> Tuple[int, np.ndarray, np.ndarray, List[int]]:
        state = self._build_state(task, pending_load=pending_load)
        mask = self._make_action_mask(candidates)
        valid_indices = np.flatnonzero(mask > 0.0)
        if valid_indices.size == 0:
            valid_indices = np.arange(self.action_dim)
            mask = np.ones(self.action_dim, dtype=np.float32)

        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        scores = self.actor(state_tensor).squeeze(0).detach().cpu().numpy()
        if not self.deterministic and self.noise_std > 0.0:
            scores = scores + np.random.normal(0.0, self.noise_std, size=scores.shape).astype(np.float32)
        masked_scores = scores.copy()
        if self.pending_load_penalty > 0.0 and pending_load:
            for idx, node_name in enumerate(self.node_order):
                masked_scores[idx] -= self.pending_load_penalty * float(pending_load.get(str(node_name), 0))
        masked_scores[mask <= 0.0] = -np.inf
        action_index = int(np.argmax(masked_scores))
        if action_index not in set(int(i) for i in valid_indices):
            action_index = int(random.choice(valid_indices.tolist()))

        action_vector = np.zeros(self.action_dim, dtype=np.float32)
        action_vector[action_index] = 1.0
        return action_index, state, action_vector, mask.astype(np.int8).tolist()

    @torch.no_grad()
    def select_actions(
        self,
        tasks: Sequence[Task],
        candidates_list: Sequence[Sequence[str]],
        initial_pending_load: Optional[Dict[str, int]] = None,
    ) -> List[Tuple[int, np.ndarray, np.ndarray, List[int]]]:
        decisions: List[Tuple[int, np.ndarray, np.ndarray, List[int]]] = []
        pending_load = dict(initial_pending_load or {})
        for node_name in self.node_order:
            pending_load.setdefault(str(node_name), 0)
        for task, candidates in zip(tasks, candidates_list):
            decision = self.select_action(task, candidates, pending_load=pending_load)
            action_index = int(decision[0])
            pending_load[self.action_to_node_name(action_index)] += 1
            decisions.append(decision)
        return decisions

    def store_transition(
        self,
        *,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        mask: Sequence[int],
    ) -> None:
        self._episode_transitions.append((
            np.asarray(state, dtype=np.float32),
            np.asarray(action, dtype=np.float32),
            float(reward),
            np.asarray(mask, dtype=np.float32),
        ))

    def _append_replay(self, transition: DDPGReplayTransition) -> None:
        if len(self.replay_buffer) < self.memory_size:
            self.replay_buffer.append(transition)
        else:
            self.replay_buffer[self.replay_pos] = transition
        self.replay_pos = (self.replay_pos + 1) % self.memory_size

    def finish_episode(self, terminal_reward: float = 0.0) -> None:
        if not self._episode_transitions:
            return
        last_index = len(self._episode_transitions) - 1
        for idx, (state, action, reward, mask) in enumerate(self._episode_transitions):
            done = idx == last_index
            actual_reward = float(reward)
            if done:
                next_state = state
                next_mask = mask
                actual_reward += float(terminal_reward)
            else:
                next_state = self._episode_transitions[idx + 1][0]
                next_mask = self._episode_transitions[idx + 1][3]
            self._append_replay(DDPGReplayTransition(
                state=state,
                action=action,
                reward=float(actual_reward),
                next_state=np.asarray(next_state, dtype=np.float32),
                mask=np.asarray(mask, dtype=np.float32),
                next_mask=np.asarray(next_mask, dtype=np.float32),
                done=bool(done),
            ))
        self._episode_transitions = []

    def update(self) -> Dict[str, float]:
        if len(self.replay_buffer) < self.batch_size:
            return {}

        batch = random.sample(self.replay_buffer, self.batch_size)
        states = torch.tensor(np.stack([b.state for b in batch]), dtype=torch.float32, device=self.device)
        actions = torch.tensor(np.stack([b.action for b in batch]), dtype=torch.float32, device=self.device)
        rewards = torch.tensor([b.reward for b in batch], dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor(np.stack([b.next_state for b in batch]), dtype=torch.float32, device=self.device)
        masks = torch.tensor(np.stack([b.mask for b in batch]), dtype=torch.float32, device=self.device)
        next_masks = torch.tensor(np.stack([b.next_mask for b in batch]), dtype=torch.float32, device=self.device)
        dones = torch.tensor([b.done for b in batch], dtype=torch.float32, device=self.device).unsqueeze(1)

        with torch.no_grad():
            next_actions = self._masked_argmax_action_tensor(self.actor_target(next_states), next_masks)
            target_q = self.critic_target(next_states, next_actions)
            q_target = rewards + (1.0 - dones) * self.gamma * target_q

        q_eval = self.critic(states, actions)
        critic_loss = nn.functional.smooth_l1_loss(q_eval, q_target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        actor_loss_value = float("nan")
        if self.learn_step_counter % self.actor_update_delay == 0:
            actor_actions = self._masked_softmax_action_tensor(self.actor(states), masks)
            actor_loss = -self.critic(states, actor_actions).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
            self.actor_optimizer.step()
            actor_loss_value = float(actor_loss.item())
            for target_param, param in zip(self.actor_target.parameters(), self.actor.parameters()):
                target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

        self.learn_step_counter += 1
        self.noise_std = max(self.noise_min, self.noise_std * self.noise_decay)
        return {
            "actor_loss": actor_loss_value,
            "critic_loss": float(critic_loss.item()),
            "noise_std": float(self.noise_std),
        }

    def save(self, file_path: str) -> None:
        torch.save({
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "config": {
                "node_order": list(self.node_order),
                "global_node_order": list(self.global_node_order),
                "state_feature_mode": str(self.state_feature_mode),
                "task_embedding_dim": int(self.task_embedding_dim),
                "state_dim": int(self.state_dim),
                "action_dim": int(self.action_dim),
                "noise_std": float(self.noise_std),
                "pending_load_penalty": float(self.pending_load_penalty),
                "actor_update_delay": int(self.actor_update_delay),
                "actor_softmax_temperature": float(self.actor_softmax_temperature),
                "learn_step_counter": int(self.learn_step_counter),
            },
        }, file_path)

    def load(self, file_path: str) -> None:
        try:
            payload = torch.load(file_path, map_location=self.device, weights_only=False)
        except TypeError:
            payload = torch.load(file_path, map_location=self.device)
        self.actor.load_state_dict(payload["actor"])
        self.actor_target.load_state_dict(payload["actor_target"])
        self.critic.load_state_dict(payload["critic"])
        self.critic_target.load_state_dict(payload["critic_target"])
        self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
        self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        config = payload.get("config", {})
        self.noise_std = float(config.get("noise_std", self.noise_std))
        self.pending_load_penalty = float(config.get("pending_load_penalty", self.pending_load_penalty))
        self.actor_update_delay = int(config.get("actor_update_delay", self.actor_update_delay))
        self.actor_softmax_temperature = float(config.get("actor_softmax_temperature", self.actor_softmax_temperature))
        self.learn_step_counter = int(config.get("learn_step_counter", self.learn_step_counter))


def load_dag_template_pool(dag_dir: Path) -> List[Path]:
    """从目录加载 DAG JSON 模板池。"""
    if not dag_dir.exists() or not dag_dir.is_dir():
        raise FileNotFoundError(f"DAG template dir not found: {dag_dir}")
    candidates = sorted(dag_dir.glob("*.json"))
    if not candidates:
        raise FileNotFoundError(f"No DAG JSON templates found in: {dag_dir}")
    return candidates


def load_application_from_template(dag_json: Path, *, application_id: str, src_name: str) -> Application:
    # 读取 JSON 数据
    with open(dag_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 如果有 dag_id 但没有 application_id，将 dag_id 映射为 application_id
    if 'dag_id' in data and 'application_id' not in data:
        data['application_id'] = data['dag_id']

    # 使用传入的 application_id 覆盖（确保每个实例有唯一ID）
    data['application_id'] = application_id

    # 从修改后的字典创建应用
    app = Application.from_dict(data)
    app.auto_initialize = False

    for task_key, task in app.tasks.items():
        if not _is_special_task_id(str(task_key)):
            task.src_name = src_name
        task.id = f"{application_id}:{task_key}"

    # Start 节点作为"已完成"的哨兵，确保第1层任务可被释放
    if "Start" in app.tasks:
        app.mark_task_completed("Start")
    app.validate_dag(raise_on_error=True)
    return app


def _pick_src_node_name(scenario: Scenario) -> str:
    nodes = scenario.get_nodes()
    wireless = [name for name, node in nodes.items() if getattr(node, "flag_only_wireless", False)]
    if wireless:
        return sorted(wireless)[0]
    return sorted(nodes.keys())[0]


def _pick_action_nodes(scenario: Scenario) -> List[str]:
    nodes = scenario.get_nodes()
    action_nodes = []
    for name, node in nodes.items():
        # 通常：无线节点只负责生成任务；卸载目的地选择“有算力”的边缘/云节点
        if getattr(node, "flag_only_wireless", False):
            continue
        action_nodes.append(name)
    if not action_nodes:
        # 兜底：如果场景未标注无线/有线，则允许选择所有节点
        action_nodes = sorted(nodes.keys())
    return sorted(action_nodes)


def _node_order_from_scenario(scenario: Scenario) -> List[str]:
    if hasattr(scenario, "json_nodes") and scenario.json_nodes:
        names = [str(node.get("NodeName")) for node in scenario.json_nodes if node.get("NodeName")]
        if names:
            return names
    return sorted(scenario.get_nodes().keys())


def _eligible_action_nodes_for_task(
    scenario: Scenario,
    *,
    task: Task,
    candidate_nodes: Sequence[str],
) -> List[str]:
    required_service = task.get_service_category() if hasattr(task, "get_service_category") else getattr(task, "service_category", None)
    required_service = str(required_service) if required_service is not None else ""

    nodes = scenario.get_nodes()
    eligible: List[str] = []
    for name in candidate_nodes:
        node = nodes.get(name)
        if node is None:
            continue
        if hasattr(node, "has_service") and node.has_service(required_service):
            eligible.append(name)
    return sorted(set(eligible))


def _pick_wireless_nodes(scenario: Scenario) -> List[str]:
    nodes = scenario.get_nodes()
    wireless = [name for name, node in nodes.items() if getattr(node, "flag_only_wireless", False)]
    return sorted(wireless)


def _is_start_or_exit_service(service: str) -> bool:
    normalized = (service or "").strip().lower()
    return normalized in {"start", "exit"}


def _task_service(task: Task) -> str:
    service = task.get_service_category() if hasattr(task, "get_service_category") else getattr(task, "service_category", None)
    return str(service) if service is not None else ""


def _compute_dependency_priorities(app: Application) -> Dict[str, int]:
    """为应用内每个任务计算依赖感知优先级 h：无前驱为 0，否则为 max(pred)+1."""
    priorities: Dict[str, int] = {}
    try:
        for node in nx.topological_sort(app.graph):
            preds = list(app.graph.predecessors(node))
            if not preds:
                priorities[str(node)] = 0
            else:
                max_pred = max(int(priorities.get(str(p), 0)) for p in preds)
                priorities[str(node)] = int(max_pred) + 1
    except Exception:
        # 兜底：若拓扑排序失败（应当不会），使用简单递归计算
        def _rec(node_id: str) -> int:
            if str(node_id) in priorities:
                return priorities[str(node_id)]
            preds = list(app.graph.predecessors(node_id))
            if not preds:
                priorities[str(node_id)] = 0
                return 0
            val = max(_rec(p) for p in preds) + 1
            priorities[str(node_id)] = int(val)
            return int(val)

        for n in list(app.graph.nodes()):
            _rec(n)
    return priorities


def _compute_task_urgency(app: Application, now: float, app_ddl: float, eps: float = 1e-6) -> Dict[str, float]:
    """基于应用剩余时间为每个任务计算紧急度 rho = 1/(LST + eps)。

    这里 LST 近似为 (app.start_time + app_ddl - now)，保证非负。
    返回 task_id -> rho.
    """
    urgencies: Dict[str, float] = {}
    try:
        base_deadline = float(getattr(app, "start_time", 0.0)) + float(app_ddl)
    except Exception:
        base_deadline = float(app_ddl)
    for tid in app.tasks.keys():
        try:
            lst = max(0.0, float(base_deadline - float(now)))
        except Exception:
            lst = max(0.0, float(app_ddl))
        urgencies[str(tid)] = 1.0 / (lst + float(eps))
    return urgencies


def _task_feature_vector(
    task: Task,
    app: Application,
    now: float,
    app_ddl: float,
    priority_map: Dict[str, int],
    urgency_map: Dict[str, float],
) -> Dict[str, object]:
    """构建单个就绪任务的特征向量字典，包含 prompt 定义的各项字段。

    返回字典（后续编码器将把它转为张量/向量）。
    """
    # 输入数据大小
    d = getattr(task, "input_data_size", None)
    if d is None:
        d = getattr(task, "data_size", None)
    if d is None:
        # 兜底为 0
        try:
            d = float(getattr(task, "input_size", 0.0))
        except Exception:
            d = 0.0

    # 所需 CPU cycles / 工作量
    A = getattr(task, "workload", None)
    if A is None:
        A = getattr(task, "cycles", None)
    if A is None:
        try:
            A = float(getattr(task, "required_cycles", 0.0))
        except Exception:
            A = 0.0

    # 服务类型
    k = _task_service(task)

    # ready time
    T_rdy = float(getattr(task, "ready_time", now))

    # dependency-aware priority
    h = int(priority_map.get(str(task.id), priority_map.get(str(getattr(task, "application_node_id", task.id)), 0)))

    # urgency
    rho = float(urgency_map.get(str(task.id), urgency_map.get(str(getattr(task, "application_node_id", task.id)), 0.0)))

    return {
        "task_id": str(task.id),
        "d": float(d),
        "A": float(A),
        "k": str(k),
        "T_rdy": float(T_rdy),
        "h": int(h),
        "rho": float(rho),
    }


def _build_es_global_embedding(
    scenario: Scenario,
    cache_nodes: Sequence[Any],
    prev_cache_indicator: Mapping[str, Dict[str, int]],
    curr_cache_indicator: Mapping[str, Dict[str, int]],
) -> Dict[str, Dict[str, object]]:
    """为每个 ES 构建全局资源与缓存状态嵌入（字典形式）。

    返回 node_name -> {F_m, Y_m, P_pre, P_t, P_cache}
    """
    embedding: Dict[str, Dict[str, object]] = {}
    nodes = scenario.get_nodes()
    for node in cache_nodes:
        node_name = str(getattr(node, "name", ""))
        if not node_name:
            continue
        # 可用计算资源（尝试多个候选属性）
        F_m = getattr(node, "available_cpu", None)
        if F_m is None:
            F_m = getattr(node, "max_cpu_freq", None)
        if F_m is None:
            F_m = getattr(node, "cpu_frequency", 0.0)

        # 缓存容量/余量
        Y_m = getattr(node, "service_cache_capacity", None)
        if Y_m is None:
            Y_m = getattr(node, "cache_capacity", 0)

        P_pre = prev_cache_indicator.get(node_name, {}) if prev_cache_indicator is not None else {}
        P_t = curr_cache_indicator.get(node_name, {}) if curr_cache_indicator is not None else {}
        P_cache = {svc: int(v) for svc, v in P_t.items()} if P_t else {}

        embedding[node_name] = {
            "F_m": float(F_m) if F_m is not None else 0.0,
            "Y_m": int(Y_m) if Y_m is not None else 0,
            "P_pre": dict(P_pre),
            "P_t": dict(P_t),
            "P_cache": dict(P_cache),
        }
    return embedding


def _encode_state_for_ddpg(
    ready_tasks_by_app: Dict[str, List[Task]],
    active_apps: Dict[str, Dict],
    scenario: Scenario,
    env: Env,
    app_ddl: float,
    cache_nodes: Sequence[Any],
    prev_cache_indicator: Mapping[str, Dict[str, int]],
    curr_cache_indicator: Mapping[str, Dict[str, int]],
) -> Dict[str, object]:
    """为当前时隙构建 DDPG 所需的编码前状态结构：任务特征列表 + 全局 ES 嵌入。

    返回包含两个键：'task_features' 和 'es_embedding'。
    'task_features' 是按 app 列表的任务特征平铺的 list。
    """
    now = float(env.controller.now)
    task_features: List[Dict[str, object]] = []
    # 先为每个 app 计算 priority 与 urgency
    for app_id, record in active_apps.items():
        app: Application = record["app"]
        priority_map = _compute_dependency_priorities(app)
        urgency_map = _compute_task_urgency(app, now=now, app_ddl=app_ddl)
        ready_tasks = ready_tasks_by_app.get(app_id, [])
        for task in ready_tasks:
            vf = _task_feature_vector(task, app, now=now, app_ddl=app_ddl, priority_map=priority_map, urgency_map=urgency_map)
            task_features.append(vf)

    es_embedding = _build_es_global_embedding(scenario, cache_nodes, prev_cache_indicator, curr_cache_indicator)

    return {"task_features": task_features, "es_embedding": es_embedding}


def _build_wireless_to_access_node_map(scenario: Scenario) -> Dict[str, str]:
    """构建无线 TD 到其接入 ES 的映射。"""
    nodes = scenario.get_nodes()
    mapping: Dict[str, str] = {}

    for node_name, node in nodes.items():
        if not getattr(node, "flag_only_wireless", False):
            continue
        access_node = getattr(node, "default_dst_node", None)
        if access_node is not None and getattr(access_node, "name", None) is not None:
            mapping[str(node_name)] = str(access_node.name)

    for node_name, node in nodes.items():
        if getattr(node, "flag_only_wireless", False):
            continue
        for wireless_node in getattr(node, "connected_wireless_nodes", []):
            wireless_name = str(getattr(wireless_node, "name", ""))
            if wireless_name and wireless_name not in mapping:
                mapping[wireless_name] = str(node_name)

    return mapping


def _application_id_from_task_id(task_id: str) -> str:
    if not isinstance(task_id, str):
        return ""
    if ":" not in task_id:
        return ""
    return task_id.split(":", 1)[0]


def _build_wireless_to_cache_nodes(
    scenario: Scenario,
    cache_nodes: Sequence[Any],
) -> Dict[str, List[str]]:
    """构建无线节点到其接入缓存节点(ES)的映射。"""
    mapping: Dict[str, Set[str]] = {}
    for node in cache_nodes:
        node_name = str(getattr(node, "name", ""))
        if not node_name:
            continue
        connected_wireless = getattr(node, "connected_wireless_nodes", None)
        if not connected_wireless:
            continue
        for wn in connected_wireless:
            wn_name = str(getattr(wn, "name", ""))
            if not wn_name:
                continue
            mapping.setdefault(wn_name, set()).add(node_name)
    return {k: sorted(v) for k, v in mapping.items()}


def _snapshot_cache_indicator(
    cache_nodes: Sequence[Any],
    service_categories: Sequence[str],
) -> Dict[str, Dict[str, int]]:
    """缓存指示变量 y_m^k：若节点 m 缓存服务 k，则为 1。"""
    snapshot: Dict[str, Dict[str, int]] = {}
    for node in cache_nodes:
        node_name = str(getattr(node, "name", ""))
        if not node_name:
            continue
        snapshot[node_name] = {
            str(svc): (1 if hasattr(node, "has_service") and node.has_service(str(svc)) else 0)
            for svc in service_categories
        }
    return snapshot


def _init_frame_request_counter(
    cache_nodes: Sequence[Any],
) -> Dict[str, Dict[str, int]]:
    return {str(getattr(node, "name", "")): {} for node in cache_nodes if getattr(node, "name", None) is not None}


def build_service_dependency_counts_for_apps(
    apps: Sequence[Application],
) -> Dict[Tuple[str, str], int]:
    """将任务级 DAG 依赖映射为服务级依赖，并统计每条服务依赖的出现次数。

    规则：
    - 对每条任务依赖边 (u -> v)，取 u 任务服务 Su、v 任务服务 Sv,累加 (Su -> Sv) 计数。
    - 跳过 Start/Exit 任务节点，以及服务为 Start/Exit 的节点。
    - 跳过 Su == Sv 的自依赖（与 core.task.Application.build_service_dependency_graph 的行为一致）。
    """
    counts: Dict[Tuple[str, str], int] = {}
    for app in apps:
        for u, v in list(app.graph.edges()):
            if _is_special_task_id(str(u)) or _is_special_task_id(str(v)):
                continue
            tu = app.tasks.get(u)
            tv = app.tasks.get(v)
            if tu is None or tv is None:
                continue
            su = _task_service(tu)
            sv = _task_service(tv)
            if _is_start_or_exit_service(su) or _is_start_or_exit_service(sv):
                continue
            if su == sv:
                continue
            key = (su, sv)
            counts[key] = int(counts.get(key, 0)) + 1
    return counts


def build_service_dependency_graph_for_apps(apps: Sequence[Application]) -> "nx.DiGraph":
    """构建服务依赖图：节点=服务，边=依赖，权重=频次。"""
    counts = build_service_dependency_counts_for_apps(apps)
    graph = nx.DiGraph()
    for (u, v), cnt in counts.items():
        graph.add_edge(u, v, weight=int(cnt))
    return graph


def _build_export_metadata(scenario: Scenario, *, app_ddl: float) -> Dict[str, float]:
    es_max_cpu_freq = float("nan")
    cs_max_cpu_freq = float("nan")

    for node in scenario.get_nodes().values():
        if getattr(node, "flag_only_wireless", False):
            continue
        node_cpu_freq = float(getattr(node, "max_cpu_freq", getattr(node, "cpu_frequency", 0.0)) or 0.0)
        if getattr(node, "is_cloud", False):
            cs_max_cpu_freq = node_cpu_freq if not math.isfinite(cs_max_cpu_freq) else max(cs_max_cpu_freq, node_cpu_freq)
        else:
            es_max_cpu_freq = node_cpu_freq if not math.isfinite(es_max_cpu_freq) else max(es_max_cpu_freq, node_cpu_freq)

    return {
        "app_ddl": float(app_ddl),
        "ES_MaxCpuFreq": es_max_cpu_freq,
        "CS_MaxCpuFreq": cs_max_cpu_freq,
    }


def _format_cpu_freq(value: object) -> str:
    try:
        cpu_freq = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not math.isfinite(cpu_freq):
        return "nan"
    return f"{cpu_freq:.0f} Hz"


def _format_seconds(value: object) -> str:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not math.isfinite(seconds):
        return "nan"
    return f"{seconds:.2f} s"


def _format_export_metadata(export_metadata: Mapping[str, object]) -> str:
    return (
        f"ES MaxCpuFreq={_format_cpu_freq(export_metadata.get('ES_MaxCpuFreq'))}, "
        f"CS MaxCpuFreq={_format_cpu_freq(export_metadata.get('CS_MaxCpuFreq'))}, "
        f"ES ServiceCacheCapacity={export_metadata.get('ES_ServiceCacheCapacity', 'nan')}, "
        f"DDL={_format_seconds(export_metadata.get('app_ddl'))}"
    )


def _attach_export_metadata(row: Mapping[str, object], export_metadata: Mapping[str, object]) -> Dict[str, object]:
    merged = dict(export_metadata)
    merged.update(row)
    return merged


def _save_and_plot_episode_summaries(
        *,
        episode_summaries: List[Dict[str, object]],
        episodes: int,  # 修改类型提示为 int
        arrival_prob : float,
        d3qn_lr: float,
        ddpg_lr: float,
        nodes: int,
        wireless_nodes: int,
        out_dir: Path,
        export_metadata: Optional[Mapping[str, object]] = None,
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(episode_summaries)

    episodes_col = df.get("episode", pd.Series(dtype=float))  # 重命名变量避免冲突
    weighted_makeSpan_energy = pd.to_numeric(df.get("Weighted_MakeSpan_Energy", pd.Series(dtype=float)), errors="coerce")
    avg_dag_time = pd.to_numeric(df.get("dag_makespan_avg(S)", pd.Series(dtype=float)), errors="coerce")
    num_slots = df.get("num_slots", pd.Series(dtype=int)).iloc[0] if not df.empty else 0

    csv_path = out_dir / f"nodes{nodes}_wirelessnodes{wireless_nodes}_{num_slots}slots_{episodes}_episodes_{arrival_prob}_prob_{d3qn_lr}_D3QNlr_{ddpg_lr}_DDPGlr_summary.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(episodes_col, weighted_makeSpan_energy, linewidth=1.5)
    axes[0].set_ylabel("Weighted_MakeSpan_Energy")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(episodes_col, avg_dag_time, linewidth=1.5)
    axes[1].set_ylabel("avg_dag_completion_time (s)")
    axes[1].set_xlabel("episode")
    axes[1].grid(True, alpha=0.3)

    if not df.empty and export_metadata:
        fig.suptitle(_format_export_metadata(export_metadata))
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        fig.tight_layout()
    png_path = out_dir / f"nodes{nodes}_wirelessnodes{wireless_nodes}_{num_slots}slots_{episodes}_episodes_{arrival_prob}_prob_{d3qn_lr}_D3QNlr_{ddpg_lr}_DDPGlr_summary.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    return csv_path, png_path

def run_episode(
    *,
    env: Env,
    scenario: Scenario,
    dag_templates: Sequence[Path],
    policy: Any,
    seed: int,
    task_arrival_prob: float,
    num_slots: int,
    time_step: Optional[float] = None,
    max_steps: int = 20000,
    train_policy: bool = True,

    service_seq_encoder: Optional["ServiceDependencySequenceEncoder"] = None,
    cache_policy: Optional[D3QNCachePolicy] = None,
    cache_train_freq: int = 200,
    cache_update_every: int = 1,
    ddpg_updates_per_episode: int = 1,
    app_ddl: float = 12.0,
    ddl_norm_ref: float = 1,
    energy_norm_ref: float = 0.01,
) -> Tuple[Dict, Dict, Dict[int, "nx.DiGraph"], Dict[int, Any]]:
    """按 time-slot 推进仿真：每个无线节点按概率生成一个 DAG 应用，然后并发卸载执行。

    返回：
    - filtered_task_info: 过滤掉 Start/Exit 的 task_info
    - summary: 简要统计(completed/failed/makespan)
    - slot_service_dependency_graphs: 时隙级服务依赖图(nx.DiGraph),边权重=频次
    - slot_service_state_by_slot: 若提供 service_seq_encoder，则每个时隙的状态编码（默认存为可序列化 list）
    """

    if not (0.0 <= float(task_arrival_prob) <= 1.0):
        raise ValueError("task_arrival_prob must be in [0, 1]")
    if num_slots <= 0:
        raise ValueError("num_slots must be positive")
    if cache_update_every <= 0:
        raise ValueError("cache_update_every must be positive")
    if app_ddl <= 0:
        raise ValueError("app_ddl must be positive")
    if energy_norm_ref <= 0:
        raise ValueError("energy_norm_ref must be positive")

    step = float(time_step if time_step is not None else getattr(env, "time_slot", 1.0))
    wireless_nodes = _pick_wireless_nodes(scenario)
    if not wireless_nodes:
        raise RuntimeError("No wireless nodes detected in scenario (flag_only_wireless=True)")
    if not dag_templates:
        raise ValueError("dag_templates cannot be empty")

    _log(f"\n{'='*80}")
    _log("DAG Task Offloading - Simulation Start")
    _log(f"{'='*80}")
    _log(f"Loaded {len(dag_templates)} DAGs")
    _log(f"Time slot duration: {step:.2f}s")
    _log(f"Simulating {num_slots} time slots")
    _log(f"Task arrival probability: {float(task_arrival_prob):.2f}")
    _log(f"{'='*80}\n")

    # RandomPolicy 使用的是模块级 random；这里固定 seed 以便可复现
    random.seed(int(seed))

    # 候选卸载目的节点（不含无线节点）；后续会基于任务服务进一步过滤
    base_action_nodes = _pick_action_nodes(scenario)

    policy_map: Dict[str, Any] = policy if isinstance(policy, dict) else {}
    if policy_map:
        policy_iter = policy_map.values()
    else:
        policy_iter = [policy]
    for _agent_policy in policy_iter:
        if hasattr(_agent_policy, "reset_episode"):
            _agent_policy.reset_episode()
    pending_ddpg_by_agent: Dict[str, Dict[str, PendingDDPGRecord]] = {}
    task_agent_map: Dict[str, str] = {}

    _log(f"Wireless nodes: {wireless_nodes}")
    _log(f"Action nodes: {base_action_nodes}\n")

    rng = random.Random(int(seed))
    app_counter = 0

    active_apps: Dict[str, Dict] = {}
    all_apps_created = 0
    all_tasks_created = 0
    aborted_tasks = 0
    failed_apps = 0
    skipped_apps = 0

    dag_makespans: List[float] = []
    dag_makespan_by_app: Dict[str, float] = {}
    app_src_by_app: Dict[str, str] = {}
    dag_makespans_by_agent: Dict[str, List[float]] = {}

    # 时隙级服务依赖统计：slot_index -> {(service_u, service_v): count}
    slot_service_dependency_counts: Dict[int, Dict[Tuple[str, str], int]] = {}
    # 时隙级服务依赖图：slot_index -> nx.DiGraph
    slot_service_dependency_graphs: Dict[int, "nx.DiGraph"] = {}
    # 时隙级服务依赖图的状态编码：slot_index -> state (Tensor 或 list)
    slot_service_state_by_slot: Dict[int, Any] = {}

    # 缓存策略相关
    cache_train_freq = max(1, int(cache_train_freq))
    cache_update_every = max(1, int(cache_update_every))
    cache_nodes = [
        node
        for node in scenario.get_nodes().values()
        if not getattr(node, "flag_only_wireless", False)
        and not getattr(node, "is_cloud", False)
        and (node.service_cache_capacity or 0) > 0
    ]

    cache_rewards: List[float] = []
    cache_fetch_costs: List[float] = []
    episode_cache_hit_count_total = 0.0
    episode_cache_request_count_total = 0.0

    cache_node_name_set = {str(getattr(node, "name", "")) for node in cache_nodes}
    wireless_to_access_node = _build_wireless_to_access_node_map(scenario)
    wireless_to_cache_nodes = _build_wireless_to_cache_nodes(scenario, cache_nodes)
    service_categories = list(getattr(cache_policy, "service_categories", [])) if cache_policy is not None else []
    service_sizes = dict(getattr(cache_policy, "service_sizes", {})) if cache_policy is not None else {}

    prev_cache_indicator = _snapshot_cache_indicator(cache_nodes, service_categories) if cache_policy is not None else {}
    curr_cache_indicator = dict(prev_cache_indicator)
    frame_request_counts: Dict[str, Dict[str, int]] = _init_frame_request_counter(cache_nodes)
    historical_request_counts: Dict[str, Dict[str, int]] = _init_frame_request_counter(cache_nodes)

    pending_cache_step_records: List[Tuple] = []
    pending_cache_global_record: Optional[Dict[str, object]] = None
    cache_frame_counter = 0

    def total_regular_tasks(app: Application) -> int:
        return len([k for k in app.tasks.keys() if not _is_special_task_id(str(k))])

    def completed_regular_tasks(app: Application) -> int:
        # 依赖 Task.deallocate -> Application.mark_task_completed 自动推进
        return len([tid for tid in app._completed if not _is_special_task_id(str(tid))])  # noqa: SLF001

    # 上限防止死循环（允许超过 horizon 一直运行到 max_steps）
    max_total_slots = int(max_steps)

    pbar = tqdm(total=0, desc="Completed tasks", unit="task")
    pbar_total_completed = 0

    total_slots = 0

    for slot_k in range(max_total_slots):

        if not active_apps and slot_k >= num_slots:
            break

        now = float(env.controller.now)

        # 收集当前时隙新生成的 DAG（用于构建时隙级服务依赖图）
        slot_created_apps: List[Application] = []

        # 1) 固定 horizon 内：每个无线节点按概率生成一个应用（从模板池随机抽取）
        if slot_k < num_slots:
            for wn in wireless_nodes:
                if rng.random() >= float(task_arrival_prob):
                    continue
                selected = rng.choice(list(dag_templates))
                app_id = f"app{app_counter}_slot{slot_k}_{wn}"
                app_counter += 1

                app = load_application_from_template(selected, application_id=app_id, src_name=wn)
                # Start 节点哨兵已在 load_application_from_template 里处理

                # 这里的 start_time 作为“生成时间”，用于 makespan=finish-start
                app.start_time = float(now)
                total_tasks = total_regular_tasks(app)

                if total_tasks <= 0:
                    skipped_apps += 1
                    all_apps_created += 1
                    _log(
                        f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                        f"DAG {app_id} skipped (no regular tasks)"
                    )
                else:
                    access_agent = str(wireless_to_access_node.get(str(wn), ""))
                    active_apps[app_id] = {
                        "app": app,
                        "submitted": set(),
                        "total_tasks": total_tasks,
                        "created_at": now,
                        "template": selected.name,
                        "src": wn,
                        "agent": access_agent,
                    }
                    app_src_by_app[str(app_id)] = str(wn)
                    slot_created_apps.append(app)
                    all_apps_created += 1
                    all_tasks_created += int(total_tasks)

        # 1.1) 构建本时隙的服务依赖图（边权重=频次）
        if slot_created_apps:
            slot_counts = build_service_dependency_counts_for_apps(slot_created_apps)
            if slot_counts:
                slot_service_dependency_counts[int(slot_k)] = slot_counts
                slot_service_dependency_graphs[int(slot_k)] = build_service_dependency_graph_for_apps(slot_created_apps)

        # 1.2)每个时隙：用过去 window_size 个时隙的服务依赖图做 GAT->LSTM 编码
        # 这里把“当前时隙新生成的 DAG”也纳入历史窗口（因为 slot_graphs 已写入）。
        if service_seq_encoder is not None:
            try:
                state = service_seq_encoder.encode_from_slot_dict(
                    slot_service_dependency_graphs,
                    end_slot_inclusive=int(slot_k),
                )
                try:
                    slot_service_state_by_slot[int(slot_k)] = state.detach().cpu().tolist()
                except Exception:
                    slot_service_state_by_slot[int(slot_k)] = state
            except Exception as e:
                slot_service_state_by_slot[int(slot_k)] = {"error": str(e)}

        # 1.3)每个时间框起点：基于 D3QN 的缓存决策
        cache_step_records: List[Tuple] = []
        cache_global_record: Optional[Dict[str, object]] = None
        if cache_policy is not None and cache_nodes and (slot_k % cache_update_every == 0):
            frame_request_counts = _init_frame_request_counter(cache_nodes)
            if hasattr(cache_policy, "set_request_context"):
                cache_policy.set_request_context(historical_request_counts, prev_cache_indicator)
            if hasattr(cache_policy, "select_actions_global"):
                cache_global_record = cache_policy.select_actions_global(cache_nodes)
                for node, action_vec in zip(cache_global_record.get("nodes", []), cache_global_record.get("actions", [])):
                    cache_policy.apply_action(node, action_vec)
                pending_cache_global_record = cache_global_record
                pending_cache_step_records = []
            else:
                cache_step_records = cache_policy.select_actions(cache_nodes)
                for node, _state_vec, _lstm_hist, action_vec in cache_step_records:
                    cache_policy.apply_action(node, action_vec)
                pending_cache_step_records = list(cache_step_records)
                pending_cache_global_record = None
            curr_cache_indicator = _snapshot_cache_indicator(cache_nodes, service_categories)

        # 2) 为所有活跃应用释放就绪任务并卸载（同一 agent 内批量决策）
        failed_app_ids: Set[str] = set()
        ready_tasks_by_app: Dict[str, List[Task]] = {}
        task_candidates: Dict[str, List[str]] = {}
        task_ingress_agent: Dict[str, str] = {}

        for app_id, record in list(active_apps.items()):
            app: Application = record["app"]
            submitted: Set = record["submitted"]
            ready_tasks = app.get_ready_tasks(exclude=submitted, include_special=False)
            if not ready_tasks:
                continue
            ready_tasks_by_app[app_id] = []
            for task in ready_tasks:
                wireless_name = str(getattr(task, "src_name", None) or record.get("src") or "")
                ingress_agent = str(wireless_to_access_node.get(wireless_name, record.get("agent") or ""))
                if not ingress_agent:
                    _log(
                        f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                        f"DAG {app_id} failed (wireless node {wireless_name} has no access ES)"
                    )
                    failed_app_ids.add(app_id)
                    ready_tasks_by_app.pop(app_id, None)
                    break
                eligible_nodes = _eligible_action_nodes_for_task(
                    scenario,
                    task=task,
                    candidate_nodes=base_action_nodes,
                )
                if not eligible_nodes:
                    _log(
                        f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                        f"DAG {app_id} failed (no eligible nodes for service "
                        f"'{task.get_service_category()}')"
                    )
                    failed_app_ids.add(app_id)
                    ready_tasks_by_app.pop(app_id, None)
                    break
                ready_tasks_by_app[app_id].append(task)
                task_candidates[str(task.id)] = list(eligible_nodes)
                task_ingress_agent[str(task.id)] = ingress_agent

        # 构建本时隙供 DDPG 使用的编码状态（任务特征列表 + 全局 ES 嵌入）
        try:
            ddpg_slot_state = _encode_state_for_ddpg(
                ready_tasks_by_app=ready_tasks_by_app,
                active_apps=active_apps,
                scenario=scenario,
                env=env,
                app_ddl=app_ddl,
                cache_nodes=cache_nodes,
                prev_cache_indicator=prev_cache_indicator,
                curr_cache_indicator=curr_cache_indicator,
            )
        except Exception:
            ddpg_slot_state = {"task_features": [], "es_embedding": {}}

        # 按 agent 划分 task_features，便于后续为每个 agent 的 DDPG Actor 提供局部视图
        ddpg_state_by_agent: Dict[str, Dict[str, object]] = {}
        es_emb = ddpg_slot_state.get("es_embedding", {})
        for tf in ddpg_slot_state.get("task_features", []):
            tid = str(tf.get("task_id", ""))
            agent = str(task_ingress_agent.get(tid, ""))
            ddpg_state_by_agent.setdefault(agent, {"task_features": [], "es_embedding": es_emb})["task_features"].append(tf)

        # Legacy interface probing is disabled; the offloading path below uses DDPG directly.
        if False:
            # policy_map 可能为空，policy 可能是单个实例或 dict
            for agent_key, agent_state in ddpg_state_by_agent.items():
                agent_policy = policy_map.get(str(agent_key)) if policy_map else policy
                if agent_policy is None:
                    continue
                # 兼容不同的 DDPG 接口：优先使用 select_actions_ddpg(agent_state)
                decisions = None
                if hasattr(agent_policy, "select_actions_ddpg"):
                    try:
                        decisions = agent_policy.select_actions_ddpg(agent_state)
                    except Exception:
                        decisions = None
                elif hasattr(agent_policy, "select_actions"):
                    # 备选：某些策略实现将 select_actions 用于连续动作
                    try:
                        decisions = agent_policy.select_actions(agent_state)
                    except Exception:
                        decisions = None

                # 解析 decisions，支持多种返回格式：
                # - dict {task_id: dst_name}
                # - list of (task_id, dst_name)
                # - list of dst_name aligned with task_features order
                if decisions is None:
                    continue
                if isinstance(decisions, dict):
                    for tid, dst in decisions.items():
                        # 填充 task_action_records，action 用 0 占位
                        task_action_records[str(tid)] = (0, {}, 0.0, 0.0, [], str(dst), str(agent_key))
                elif isinstance(decisions, (list, tuple)):
                    # 判断元素类型
                    if len(decisions) == 0:
                        continue
                    first = decisions[0]
                    if isinstance(first, (list, tuple)) and len(first) >= 2:
                        # list of (task_id, dst)
                        for item in decisions:
                            try:
                                tid = str(item[0])
                                dst = str(item[1])
                                task_action_records[tid] = (0, {}, 0.0, 0.0, [], dst, str(agent_key))
                            except Exception:
                                continue
                    else:
                        # list of dst aligned with task_features order
                        tfs = agent_state.get("task_features", [])
                        for tf, dst in zip(tfs, decisions):
                            tid = str(tf.get("task_id", ""))
                            dst_name = str(dst)
                            task_action_records[tid] = (0, {}, 0.0, 0.0, [], dst_name, str(agent_key))

        # 2.1) 批量决策：同一 agent 在一个时隙对所有就绪任务一起推理
        task_action_records: Dict[str, Tuple[int, np.ndarray, np.ndarray, List[int], str, str]] = {}
        tasks_by_agent: Dict[str, List[Task]] = {}
        candidates_by_agent: Dict[str, List[List[str]]] = {}
        for app_id, tasks in ready_tasks_by_app.items():
            if app_id in failed_app_ids:
                continue
            for task in tasks:
                agent_key = str(task_ingress_agent.get(str(task.id), ""))
                if not agent_key:
                    continue
                tasks_by_agent.setdefault(agent_key, []).append(task)
                candidates_by_agent.setdefault(agent_key, []).append(task_candidates[str(task.id)])

        slot_pending_load = {node_name: 0 for node_name in base_action_nodes}
        for agent_key, tasks in tasks_by_agent.items():
            agent_policy = policy_map.get(str(agent_key)) if policy_map else policy
            if agent_policy is None:
                continue
            candidates_list = candidates_by_agent.get(agent_key, [])
            if hasattr(agent_policy, "select_actions"):
                try:
                    decisions = agent_policy.select_actions(tasks, candidates_list, initial_pending_load=slot_pending_load)
                except TypeError:
                    decisions = agent_policy.select_actions(tasks, candidates_list)
            else:
                decisions = []
                for task, candidates in zip(tasks, candidates_list):
                    try:
                        decision = agent_policy.select_action(task, candidates=candidates, pending_load=slot_pending_load)
                    except TypeError:
                        decision = agent_policy.select_action(task, candidates=candidates)
                    decisions.append(decision)
            for task, decision in zip(tasks, decisions):
                action, state, action_vector, mask = decision
                dst_name = agent_policy.action_to_node_name(int(action))
                slot_pending_load[dst_name] = int(slot_pending_load.get(dst_name, 0)) + 1
                task_action_records[str(task.id)] = (
                    int(action),
                    np.asarray(state, dtype=np.float32),
                    np.asarray(action_vector, dtype=np.float32),
                    list(mask),
                    dst_name,
                    str(agent_key),
                )

        # 2.2) 按应用顺序提交任务（保持原有失败语义）
        for app_id, record in list(active_apps.items()):
            if app_id in failed_app_ids:
                continue
            app: Application = record["app"]
            submitted: Set = record["submitted"]
            ready_tasks = ready_tasks_by_app.get(app_id, [])
            for task in ready_tasks:
                submitted.add(task.application_node_id if task.application_node_id is not None else task.id)
                action_record = task_action_records.get(str(task.id))
                if action_record is None:
                    continue
                action, state, action_vector, mask, dst_name, agent_key = action_record
                pending_ddpg_by_agent.setdefault(str(agent_key), {})[str(task.id)] = PendingDDPGRecord(
                    state=np.asarray(state, dtype=np.float32),
                    action_index=int(action),
                    action_vector=np.asarray(action_vector, dtype=np.float32),
                    mask=list(mask),
                )
                task_agent_map[str(task.id)] = str(agent_key)
                try:
                    env.process(task=task, dst_name=dst_name)
                except Exception as exc:  # noqa: BLE001
                    _log(
                        f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                        f"DAG {app_id} failed during env.process ({exc})"
                    )
                    agent_key = task_agent_map.get(str(task.id))
                    if agent_key is not None:
                        agent_policy = policy_map.get(agent_key) if policy_map else policy
                        pending = pending_ddpg_by_agent.get(agent_key, {}).pop(str(task.id), None)
                        if pending is not None and hasattr(agent_policy, "store_transition"):
                            agent_policy.store_transition(
                                state=pending.state,
                                action=pending.action_vector,
                                reward=-1e3,
                                mask=pending.mask,
                            )
                        task_agent_map.pop(str(task.id), None)
                    failed_app_ids.add(app_id)
                    break

                # 记录时间框内的服务请求次数 Ψ_m^k(ℓ)
                if cache_policy is not None and cache_nodes:
                    service_name = _task_service(task)
                    if service_name and not _is_start_or_exit_service(service_name):
                        src_td = str(getattr(task, "src_name", None) or record.get("src") or "")
                        associated_nodes = wireless_to_cache_nodes.get(src_td, [])
                        if not associated_nodes and str(dst_name) in cache_node_name_set:
                            associated_nodes = [str(dst_name)]
                        for es_name in associated_nodes:
                            per_node = frame_request_counts.setdefault(str(es_name), {})
                            per_node[service_name] = int(per_node.get(service_name, 0)) + 1
                _log(
                    f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                    f"Task {task.id} -> {dst_name}"
                )

        if failed_app_ids:
            for app_id in failed_app_ids:
                record = active_apps.pop(app_id, None)
                if record is None:
                    continue
                app: Application = record["app"]
                remaining = max(0, int(record["total_tasks"]) - completed_regular_tasks(app))
                aborted_tasks += remaining
                failed_apps += 1
                _log(
                    f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                    f"DAG {app_id} removed (aborted_tasks+={remaining})"
                )

        # 3) 推进仿真一个 slot
        env.run(until=env.controller.now + step)

        # 3.1) DDPG: collect rewards for tasks that finished during this slot.
        if pending_ddpg_by_agent:
            for task_id, agent_key in list(task_agent_map.items()):
                if task_id not in env.logger.task_info:
                    continue
                agent_policy = policy_map.get(agent_key) if policy_map else policy
                if agent_policy is None:
                    task_agent_map.pop(task_id, None)
                    continue
                pending = pending_ddpg_by_agent.get(agent_key, {}).pop(task_id, None)
                if pending is None:
                    continue
                reward = _reward_from_task_info(
                    env.logger.task_info[task_id],
                    env.logger.task_energy_info.get(task_id, []),
                    ddl_ref=float(app_ddl),
                    energy_ref=float(energy_norm_ref),
                )
                agent_policy.store_transition(
                    state=pending.state,
                    action=pending.action_vector,
                    reward=reward,
                    mask=pending.mask,
                )
                task_agent_map.pop(task_id, None)

        # 4) 回收已完成应用
        finished_ids = []
        slot_completed_delta = 0
        for app_id, record in list(active_apps.items()):
            app: Application = record["app"]
            completed = completed_regular_tasks(app)
            total = int(record["total_tasks"])
            if 0 < total <= completed:
                finished_ids.append(app_id)

        slot_finished_makespans: List[float] = []
        for app_id in finished_ids:
            record = active_apps.pop(app_id)
            app: Application = record["app"]

            # DAG makespan：finish_time - start_time（start_time 在创建时刻设置）
            if app.finish_time >= 0 and app.start_time >= 0:
                makespan = float(app.finish_time - app.start_time)
                dag_makespans.append(makespan)
                dag_makespan_by_app[app_id] = makespan
                slot_finished_makespans.append(makespan)
                agent_key = str(record.get("agent") or wireless_to_access_node.get(str(record.get("src")), ""))
                dag_makespans_by_agent.setdefault(agent_key, []).append(makespan)
            _log(
                f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                f"DAG {app_id} completed (template={record['template']}, src={record['src']})"
            )

        # 5) 更新进度（基于 env.logger.task_info，而不是 app 统计，避免重复计数）
        filtered_task_info = _filter_task_info(env.logger.task_info, exclude_special=True)
        total_completed_now = sum(1 for _, v in filtered_task_info.items() if v[0] == 0)
        total_failed_now = sum(1 for _, v in filtered_task_info.items() if v[0] != 0)
        if total_completed_now > pbar_total_completed:
            slot_completed_delta = total_completed_now - pbar_total_completed
            pbar_total_completed = total_completed_now
            pbar.total = max(pbar.total or 0, all_tasks_created)
            pbar.update(slot_completed_delta)

        # 5.1)（可选）缓存策略：按时间框结算奖励并训练
        terminal_ready = bool(not active_apps and (total_completed_now + total_failed_now + aborted_tasks) >= int(all_tasks_created))
        frame_end = bool((slot_k + 1) % cache_update_every == 0) or terminal_ready
        if cache_policy is not None and cache_nodes and frame_end:
            reward_by_node: Dict[str, float] = {}
            reward_vec_by_node: Dict[str, np.ndarray] = {}
            frame_hit_ratio_sum = 0.0
            frame_fetch_cost_sum = 0.0
            frame_hit_count_total = 0.0
            frame_req_count_total = 0.0
            svc_index = {str(s): i for i, s in enumerate(service_categories)}

            for node in cache_nodes:
                node_name = str(getattr(node, "name", ""))
                req_counter = frame_request_counts.get(node_name, {})
                total_req = float(sum(req_counter.values()))
                hit_vec = np.zeros(len(service_categories), dtype=np.float32)
                fetch_cost_vec = np.zeros(len(service_categories), dtype=np.float32)

                hit_count = 0.0
                for svc, cnt in req_counter.items():
                    y_mk = float(curr_cache_indicator.get(node_name, {}).get(str(svc), 0))
                    svc_key = str(svc)
                    cnt_val = float(cnt)
                    per_svc_hit = y_mk * cnt_val
                    hit_count += per_svc_hit
                    idx = svc_index.get(svc_key)
                    if idx is not None:
                        hit_vec[idx] += float(per_svc_hit)
                hit_ratio = (hit_count / total_req) if total_req > 0 else 0.0

                fetch_cost = 0.0
                r_c = GlobalParameter.Cloud_LinkBandwidth
                for svc in service_categories:
                    y_prev = int(prev_cache_indicator.get(node_name, {}).get(str(svc), 0))
                    y_curr = int(curr_cache_indicator.get(node_name, {}).get(str(svc), 0))
                    if (y_curr - y_prev) == 1:
                        w_k = float(service_sizes.get(str(svc), 0.0)) * 8 * 1024 * 1024  # MB -> bits
                        svc_fetch = (w_k / r_c)
                        fetch_cost += svc_fetch
                        idx = svc_index.get(str(svc))
                        if idx is not None:
                            fetch_cost_vec[idx] += float(svc_fetch)

                if total_req > 0:
                    reward_vec = hit_vec / float(total_req)
                else:
                    reward_vec = np.zeros(len(service_categories), dtype=np.float32)
                reward_vec = reward_vec - fetch_cost_vec

                reward_m = float(np.sum(reward_vec))
                reward_by_node[node_name] = reward_m
                reward_vec_by_node[node_name] = reward_vec.astype(np.float32)
                frame_hit_ratio_sum += float(hit_ratio)
                frame_fetch_cost_sum += float(fetch_cost)
                frame_hit_count_total += float(hit_count)
                frame_req_count_total += float(total_req)

            # 集中式：全局奖励为 sum_m r_m；分布式：每个节点使用各自 r_m
            reward_global = float(sum(reward_by_node.values()))
            cache_rewards.append(float(reward_global))
            cache_fetch_costs.append(float(frame_fetch_cost_sum))
            episode_cache_hit_count_total += float(frame_hit_count_total)
            episode_cache_request_count_total += float(frame_req_count_total)

            done_flag = bool(slot_k >= num_slots and not active_apps)
            if pending_cache_global_record is not None:
                next_global_state = cache_policy.build_global_state(cache_nodes)
                cache_policy.update_global_history(next_global_state)
                next_global_lstm = cache_policy._get_global_history()
                cache_policy.store_transition_global(
                    state=pending_cache_global_record["state"],
                    lstm_state=pending_cache_global_record["lstm_state"],
                    action=np.stack(pending_cache_global_record["actions"], axis=0),
                    reward=np.stack(
                        [
                            reward_vec_by_node.get(
                                str(getattr(node, "name", "")),
                                np.zeros(len(service_categories), dtype=np.float32),
                            )
                            for node in pending_cache_global_record.get("nodes", [])
                        ],
                        axis=0,
                    ),
                    next_state=next_global_state,
                    next_lstm_state=next_global_lstm,
                    done=done_flag,
                )
                cache_frame_counter += 1
                if cache_frame_counter > 0 and (cache_frame_counter % cache_train_freq == 0):
                    cache_policy.learn_global()
            elif pending_cache_step_records:
                for node, state_vec, lstm_hist, action_vec in pending_cache_step_records:
                    next_state_vec = cache_policy.build_state(node)
                    cache_policy.update_history(node.name, next_state_vec)
                    next_lstm = cache_policy._get_history(node.name)
                    node_reward = reward_vec_by_node.get(
                        str(node.name),
                        np.zeros(len(service_categories), dtype=np.float32),
                    )
                    cache_policy.store_transition(
                        state=state_vec,
                        lstm_state=lstm_hist,
                        action=action_vec,
                        reward=node_reward,
                        next_state=next_state_vec,
                        next_lstm_state=next_lstm,
                        done=done_flag,
                    )
                cache_frame_counter += 1
                if cache_frame_counter > 0 and (cache_frame_counter % cache_train_freq == 0):
                    cache_policy.learn()

            historical_request_counts = {
                str(node_name): {str(svc): int(cnt) for svc, cnt in dict(per_node).items()}
                for node_name, per_node in frame_request_counts.items()
            }

            prev_cache_indicator = curr_cache_indicator
        # 没有活跃应用且已全部结算时立即结束
        if not active_apps and (total_completed_now + total_failed_now + aborted_tasks) >= int(all_tasks_created):
            break

        total_slots += 1

    pbar.close()

    if True:
        for agent_key, pending_map in list(pending_ddpg_by_agent.items()):
            agent_policy = policy_map.get(agent_key) if policy_map else policy
            if agent_policy is None:
                pending_map.clear()
                continue
            for task_id, pending in list(pending_map.items()):
                if task_id in env.logger.task_info:
                    reward = _reward_from_task_info(
                        env.logger.task_info[task_id],
                        env.logger.task_energy_info.get(task_id, []),
                        ddl_ref=float(app_ddl),
                        energy_ref=float(energy_norm_ref),
                    )
                else:
                    reward = -1e3
                agent_policy.store_transition(
                    state=pending.state,
                    action=pending.action_vector,
                    reward=reward,
                    mask=pending.mask,
                )
            pending_map.clear()
        pending_ddpg_by_agent.clear()
        task_agent_map.clear()

        for agent_key, agent_policy in policy_map.items():
            agent_makespans = dag_makespans_by_agent.get(agent_key, [])
            terminal_reward = float("nan")
            if agent_makespans:
                avg_agent_makespan = float(sum(agent_makespans) / len(agent_makespans))
                terminal_reward = -min(avg_agent_makespan / max(float(app_ddl), 1e-9), 50.0)
            if not math.isfinite(terminal_reward):
                terminal_reward = 0.0
            agent_policy.finish_episode(terminal_reward)
            if train_policy:
                for _ in range(max(1, int(ddpg_updates_per_episode))):
                    agent_policy.update()

    filtered = _filter_task_info(env.logger.task_info, exclude_special=True)
    completed = sum(1 for _, v in filtered.items() if v[0] == 0)
    failed = sum(1 for _, v in filtered.items() if v[0] != 0)

    # episode 级应用能耗统计（基于 env.logger.task_energy_info 聚合）
    app_total_energy_by_app: Dict[str, float] = {}
    app_exe_energy_by_app: Dict[str, float] = {}
    app_trans_energy_by_app: Dict[str, float] = {}
    task_energy_info = getattr(env.logger, "task_energy_info", {}) or {}
    for task_id, energy_tuple in task_energy_info.items():
        if _is_special_task_id(task_id):
            continue
        app_id = _application_id_from_task_id(str(task_id))
        if not app_id:
            continue
        try:
            exe_energy = float(energy_tuple[0])
            trans_energy = float(energy_tuple[1])
        except Exception:
            continue
        total_energy = exe_energy + trans_energy
        app_total_energy_by_app[app_id] = app_total_energy_by_app.get(app_id, 0.0) + total_energy
        app_exe_energy_by_app[app_id] = app_exe_energy_by_app.get(app_id, 0.0) + exe_energy
        app_trans_energy_by_app[app_id] = app_trans_energy_by_app.get(app_id, 0.0) + trans_energy

    app_energy_total = float(sum(app_total_energy_by_app.values()))
    app_exe_energy_total = float(sum(app_exe_energy_by_app.values()))
    app_trans_energy_total = float(sum(app_trans_energy_by_app.values()))
    app_energy_avg = (app_energy_total / float(all_apps_created)) if all_apps_created > 0 else float("nan")
    app_exe_energy_avg = (app_exe_energy_total / float(all_apps_created)) if all_apps_created > 0 else float("nan")
    app_trans_energy_avg = (app_trans_energy_total / float(all_apps_created)) if all_apps_created > 0 else float("nan")
    dag_makespans_avg = float(sum(dag_makespans) / len(dag_makespans)) if dag_makespans else float("nan")
    dag_makespans_min = float(min(dag_makespans)) if dag_makespans else float("nan")
    dag_makespans_max = float(max(dag_makespans)) if dag_makespans else float("nan")
    apps_within_ddl = int(sum(1 for v in dag_makespan_by_app.values() if float(v) <= float(app_ddl)))
    app_success_rate = (apps_within_ddl / float(all_apps_created)) if all_apps_created > 0 else float("nan")
    weighted_norm_latency_energy_app, latency_norm_app, energy_norm_app = _normalized_weighted_latency_energy(
        avg_makespan=dag_makespans_avg,
        avg_energy=app_energy_avg,
        ddl_ref=float(ddl_norm_ref),
        energy_ref=float(energy_norm_ref),
    )
    total_td_count = int(len(wireless_nodes))
    td_weighted_sum_by_td: Dict[str, float] = {str(td): 0.0 for td in wireless_nodes}
    td_latency_norm_sum_by_td: Dict[str, float] = {str(td): 0.0 for td in wireless_nodes}
    td_energy_norm_sum_by_td: Dict[str, float] = {str(td): 0.0 for td in wireless_nodes}
    td_app_count_by_td: Dict[str, int] = {str(td): 0 for td in wireless_nodes}
    td_has_valid_term: Dict[str, bool] = {str(td): False for td in wireless_nodes}

    for app_id, makespan in dag_makespan_by_app.items():
        td_name = str(app_src_by_app.get(str(app_id), ""))
        if not td_name:
            continue
        app_energy = float(app_total_energy_by_app.get(str(app_id), 0.0))
        app_weighted, app_latency_norm, app_energy_norm = _normalized_weighted_latency_energy(
            avg_makespan=float(makespan),
            avg_energy=app_energy,
            ddl_ref=float(ddl_norm_ref),
            energy_ref=float(energy_norm_ref),
        )
        if not (math.isfinite(app_weighted) and math.isfinite(app_latency_norm) and math.isfinite(app_energy_norm)):
            continue
        td_weighted_sum_by_td[td_name] = td_weighted_sum_by_td.get(td_name, 0.0) + float(app_weighted)
        td_latency_norm_sum_by_td[td_name] = td_latency_norm_sum_by_td.get(td_name, 0.0) + float(app_latency_norm)
        td_energy_norm_sum_by_td[td_name] = td_energy_norm_sum_by_td.get(td_name, 0.0) + float(app_energy_norm)
        td_app_count_by_td[td_name] = int(td_app_count_by_td.get(td_name, 0)) + 1
        td_has_valid_term[td_name] = True

    active_td_count = int(sum(1 for _, has_term in td_has_valid_term.items() if has_term))
    active_td_denom = max(1, active_td_count)
    weighted_norm_latency_energy = (
        float(sum(
            td_weighted_sum_by_td[td] / float(max(1, td_app_count_by_td.get(td, 0)))
            for td, has_term in td_has_valid_term.items()
            if has_term
        ) / float(active_td_denom)) if total_td_count > 0 else float("nan")
    )
    latency_norm = (
        float(sum(
            td_latency_norm_sum_by_td[td] / float(max(1, td_app_count_by_td.get(td, 0)))
            for td, has_term in td_has_valid_term.items()
            if has_term
        ) / float(active_td_denom)) if total_td_count > 0 else float("nan")
    )
    energy_norm = (
        float(sum(
            td_energy_norm_sum_by_td[td] / float(max(1, td_app_count_by_td.get(td, 0)))
            for td, has_term in td_has_valid_term.items()
            if has_term
        ) / float(active_td_denom)) if total_td_count > 0 else float("nan")
    )
    tasks_by_node: Dict[str, int] = {}
    for _task_id, info in filtered.items():
        # info: (status, [times], (src_name, dst_name))
        try:
            _dst_name = info[2][1]
        except Exception:
            continue
        tasks_by_node[str(_dst_name)] = tasks_by_node.get(str(_dst_name), 0) + 1
    summary = {
        "num_slots": int(total_slots),
        "task_arrival_prob": float(task_arrival_prob),
        "apps_created": int(all_apps_created),
        "tasks_created": int(all_tasks_created),
        "skipped_apps": int(skipped_apps),
        "aborted_tasks": int(aborted_tasks),
        "failed_apps": int(failed_apps),
        "completed": int(completed),
        "failed": int(failed),
        "simulation_now": float(env.controller.now),
        "dag_makespan_count": int(len(dag_makespans)),
        "dag_makespan_avg": dag_makespans_avg,
        "dag_makespan_min": dag_makespans_min,
        "dag_makespan_max": dag_makespans_max,
        "app_ddl": float(app_ddl),
        "energy_norm_ref": float(energy_norm_ref),
        "apps_within_ddl": int(apps_within_ddl),
        "app_success_rate": float(app_success_rate),
        # 如需逐应用明细，可在此字典中查看
        "dag_makespan_by_app": dag_makespan_by_app,
        # 时隙级服务依赖图（边权重=该依赖在本时隙新生成 DAG 中出现的次数）
        # 为保证可 JSON 序列化，这里将 (u,v) tuple 转为 "u->v" 字符串。
        "slot_service_dependency": {
            int(slot): {f"{u}->{v}": int(cnt) for (u, v), cnt in edges.items()}
            for slot, edges in slot_service_dependency_counts.items()
        },
        "service_state_window_size": int(service_seq_encoder.window_size) if service_seq_encoder is not None else None,
        "cache_train_freq": int(cache_train_freq) if cache_policy is not None else None,
        "cache_update_every": int(cache_update_every) if cache_policy is not None else None,
        "cache_reward_total": float(sum(cache_rewards)) if cache_rewards else 0.0,
        "cache_reward_avg": float(sum(cache_rewards) / len(cache_rewards)) if cache_rewards else float("nan"),
        "cache_hit_rate_avg": (
            float(episode_cache_hit_count_total / episode_cache_request_count_total)
            if episode_cache_request_count_total > 0
            else 0.0
        ),
        "cache_fetch_cost_avg": float(sum(cache_fetch_costs) / len(cache_fetch_costs)) if cache_fetch_costs else float("nan"),
        "app_energy_total": app_energy_total,
        "app_energy_avg": float(app_energy_avg),
        "app_exe_energy_avg": float(app_exe_energy_avg),
        "app_trans_energy_avg": float(app_trans_energy_avg),
        "tasks_by_node": tasks_by_node,
        "td_count": int(total_td_count),
        "active_td_count": int(active_td_count),
        "latency_norm_by_app": float(latency_norm_app),
        "energy_norm_by_app": float(energy_norm_app),
        "Weighted_MakeSpan_Energy_by_app": float(weighted_norm_latency_energy_app),
        "latency_norm": float(latency_norm),
        "energy_norm": float(energy_norm),
        "Weighted_MakeSpan_Energy": float(weighted_norm_latency_energy_app),
        "Weighted_MakeSpan_Energy_TD": float(weighted_norm_latency_energy),
    }
    return filtered, summary, slot_service_dependency_graphs, slot_service_state_by_slot


def _normalize_compute_allocation_mode(mode: str) -> str:
    normalized = str(mode).strip().lower()
    if normalized == "crao":
        normalized = "kkt"
    if normalized not in {"equal", "kkt"}:
        raise ValueError(f"Unsupported compute allocation mode: {mode}")
    return normalized


def _resolve_event_cpu_reuse_factor(
    *,
    start_factor: float,
    end_factor: float,
    episode_index: int,
    ramp_end_episode: int,
) -> float:
    start = max(0.0, min(1.0, float(start_factor)))
    end = max(0.0, min(1.0, float(end_factor)))
    ramp_end = max(1, int(ramp_end_episode))
    if ramp_end <= 1:
        return end
    current_episode = int(episode_index) + 1
    if current_episode <= 1:
        return start
    if current_episode >= ramp_end:
        return end
    progress = float(current_episode - 1) / float(ramp_end - 1)
    return float(start + (end - start) * progress)


def create_env(
    scenario: Scenario,
    *,
    enable_logging: bool = False,
    compute_allocation_mode: str = "kkt",
    event_cpu_reuse_factor: float = 1.0,
) -> Env:
    env_config = PROJECT_ROOT / "core" / "configs" / "env_config_null.json"
    env = Env(scenario, config_file=str(env_config), enable_logging=enable_logging)
    env.compute_allocation_mode = _normalize_compute_allocation_mode(compute_allocation_mode)
    env.event_driven_cpu_reuse_factor = max(0.0, min(1.0, float(event_cpu_reuse_factor)))
    return env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DAG offloading demo (DDPG offloading + D3QN cache)")
    parser.add_argument("--nodes", type=int, default=8, help="节点数量")
    parser.add_argument("--wireless-nodes", type=int, default=25, help="无线节点数量")
    parser.add_argument("--scenario-config", type=str, default=str(PROJECT_ROOT / "examples" / "scenarios" / "configs" / "config_Node8_WirelessNode20_overlap.json"), help="Scenario JSON 配置路径",)
    parser.add_argument("--episodes", type=int, default=500, help="训练episode")
    parser.add_argument(
        "--dag-template-dir",
        type=str,
        default=str(
            PROJECT_ROOT
            / "examples"
            / "artifacts"
            / "layered_dag_demo"
            / "Mix"
        ),
        help="DAG JSON 模板池目录（*.json)",
    )
    parser.add_argument("--seed", type=int, default=32, help="随机种子(DAG生成 + 随机卸载）")
    parser.add_argument("--num-slots", type=int, default=50, help="time-slot 数（固定 horizon)")
    parser.add_argument("--task-arrival-prob", type=float, default=0.7, help="每个 time-slot 内每个无线节点生成一个应用的概率 (0~1)",)
    parser.add_argument("--task-arrival-prob-start", type=float, default=None, help="optional curriculum start arrival probability")
    parser.add_argument("--task-arrival-prob-final-episode", type=int, default=50, help="episode where arrival probability reaches --task-arrival-prob")
    parser.add_argument("--max-steps", type=int, default=20000, help="仿真最大步数（防止死循环）")
    parser.add_argument("--time-step", type=float, default=0.5, help="每步推进的仿真时长（默认 env.time_slot)")
    parser.add_argument(
        "--compute-allocation-mode",
        type=str,
        choices=["equal", "kkt", "crao"],
        default="kkt",
        help="计算资源分配策略：equal(均分) | kkt/crao(求解器)",
    )
    parser.add_argument("--app-ddl", type=float, default=12.0, help="application 时延要求 DDL（秒），用于统计按时完成数与完成率")
    parser.add_argument("--energy-norm-ref", type=float, default=0.01, help="能耗归一化基准（J），用于加权指标中的能耗归一化")
    parser.add_argument(
        "--event-cpu-reuse-factor",
        type=float,
        default=1.0,
        help="事件驱动 CPU 重平衡可复用 CPU 比例的起始值，范围 [0, 1]",
    )
    parser.add_argument(
        "--event-cpu-reuse-factor-final",
        type=float,
        default=1.0,
        help="事件驱动 CPU 重平衡可复用 CPU 比例的结束值，按 episode 从起始值线性变化到该值",
    )
    parser.add_argument(
        "--event-cpu-reuse-factor-final-episode",
        type=int,
        default=1,
        help="在第几个 episode 达到 event_cpu_reuse_factor_final，之后保持该值；例如 50 或 100",
    )

    # D3QN cache policy
    parser.add_argument("--cache-train-freq", type=int, default=2, help="缓存策略训练频率 N（每 N 个时间框更新一次）")
    parser.add_argument("--cache-update-every", type=int, default=5, help="缓存时间框长度 N（每 N 个时隙选择/应用一次缓存动作）")

    # Optional: automatically load a pretrained ServiceDependencyGATEncoder and encode slot graphs.
    parser.add_argument("--pretrained-service-gat", type=str, default=str(PROJECT_ROOT / "examples" / "Model" / "service_dependency_gat_encoder.pt"), help="预训练服务依赖 GAT encoder checkpoint 路径（若存在会自动加载；失败会跳过）",)
    parser.add_argument("--encode-service-graphs", action="store_true", help="对时隙级服务依赖图做 GAT->LSTM 编码（需要 torch + torch_geometric)",)
    parser.add_argument("--window-size", type=int, default=5, help="服务依赖图序列窗口 W")
    parser.add_argument("--D3QN-lr", type=float, default=1e-4, help="D3QN learning rate")
    parser.add_argument("--device", type=str, default=None, help="torch device,例如 cpu / cuda:0")
    parser.add_argument("--ddpg-actor-lr", type=float, default=1e-4, help="DDPG actor learning rate")
    parser.add_argument("--ddpg-critic-lr", type=float, default=1e-3, help="DDPG critic learning rate")
    parser.add_argument("--ddpg-task-embed-dim", type=int, default=None, help="GAT task embedding dim (None=auto)")
    parser.add_argument("--ddpg-hidden-dim", type=int, default=256, help="DDPG actor/critic hidden layer dim")
    parser.add_argument(
        "--ddpg-state-feature-mode",
        type=str,
        choices=["flat", "local_global"],
        default="flat",
        help="flat keeps checkpoint-compatible node features; local_global appends fixed global mean features",
    )
    parser.add_argument("--ddpg-gamma", type=float, default=0.99, help="DDPG discount factor")
    parser.add_argument("--ddpg-tau", type=float, default=0.005, help="DDPG target network soft update factor")
    parser.add_argument("--ddpg-noise-std", type=float, default=0.2, help="DDPG exploration noise std")
    parser.add_argument("--ddpg-noise-min", type=float, default=0.02, help="DDPG minimum exploration noise std")
    parser.add_argument("--ddpg-noise-decay", type=float, default=0.995, help="DDPG exploration noise decay per update")
    parser.add_argument("--ddpg-batch-size", type=int, default=256, help="DDPG replay batch size")
    parser.add_argument("--ddpg-memory-size", type=int, default=10000, help="DDPG replay buffer size")
    parser.add_argument("--ddpg-pending-load-penalty", type=float, default=0.15, help="penalty applied to nodes selected earlier in the same decision batch")
    parser.add_argument("--ddpg-updates-per-episode", type=int, default=1, help="number of DDPG gradient updates per trainable episode")
    parser.add_argument("--ddpg-actor-update-delay", type=int, default=2, help="update actor once every N critic updates")
    parser.add_argument("--ddpg-warm-start-ckpt-dir", type=str, default=None, help="optional per-agent DDPG checkpoint directory for warm start")
    parser.add_argument(
        "--ddpg-action-mode",
        type=str,
        choices=["explore", "greedy"],
        default="greedy",
        help="DDPG action mode: explore(add noise) | greedy(deterministic argmax)",
    )
    parser.add_argument("--ddpg-update-every", type=int, default=1, help="Update DDPG every N episodes")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    compute_mode = _normalize_compute_allocation_mode(args.compute_allocation_mode)

    random.seed(int(args.seed))
    try:
        import numpy as np

        np.random.seed(int(args.seed))
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(int(args.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.seed))
    except Exception:
        pass

    # ---- device selection (safe) ----
    if args.device is None:
        # 自动选择：优先 GPU，否则 CPU
        if torch.cuda.is_available():
            args.device = torch.device("cuda:0")
        else:
            args.device = torch.device("cpu")
    else:
        # 用户显式指定 --device
        args.device = torch.device(args.device)

    print(f"[DDPG] device={args.device} (cuda_available={torch.cuda.is_available()}, torch={torch.__version__})")
    print(f"[Env] ComputeAllocationMode={compute_mode}")
    print(f"[DDPG] action_mode={args.ddpg_action_mode}")

    event_cpu_reuse_factor_start = max(0.0, min(1.0, float(args.event_cpu_reuse_factor)))
    event_cpu_reuse_factor_final = max(0.0, min(1.0, float(args.event_cpu_reuse_factor_final)))
    event_cpu_reuse_factor_final_episode = max(1, int(args.event_cpu_reuse_factor_final_episode))
    print(
        "[Env] event_cpu_reuse_factor schedule: "
        f"start={event_cpu_reuse_factor_start:.4f}, end={event_cpu_reuse_factor_final:.4f}, "
        f"reach_end_episode={event_cpu_reuse_factor_final_episode}"
    )

    scenario_config_path = str(PROJECT_ROOT / "examples" / "scenarios" / "configs" / f"config_Node{args.nodes}_WirelessNode{args.wireless_nodes}_overlap.json")
    scenario = Scenario(config_file=scenario_config_path)
    src_name = _pick_src_node_name(scenario)
    export_metadata = _build_export_metadata(scenario, app_ddl=float(args.app_ddl))
    print(f"Scenario loaded from {scenario_config_path}")
    print(f"[Scenario] {_format_export_metadata(export_metadata)}")

    _log(f"Scenario config: {args.scenario_config}")
    _log(f"Task src node  : {src_name}")
    _log(f"Action nodes   : {_pick_action_nodes(scenario)}")

    dag_template_dir = Path(args.dag_template_dir)
    dag_templates = load_dag_template_pool(dag_template_dir)
    _log(f"DAG templates : {dag_template_dir} (count={len(dag_templates)})")

    episode_summaries: List[Dict[str, object]] = []

    node_order = _pick_action_nodes(scenario)
    compute_agent_nodes = list(node_order)
    cache_nodes = [
        node
        for node in scenario.get_nodes().values()
        if not getattr(node, "flag_only_wireless", False)
        and not getattr(node, "is_cloud", False)
        and (node.service_cache_capacity or 0) > 0
    ]
    policies_by_agent: Dict[str, DDPGOffloadingPolicy] = {}
    ddpg_deterministic = str(args.ddpg_action_mode).strip().lower() == "greedy"
    for agent_name in compute_agent_nodes:
        policies_by_agent[str(agent_name)] = DDPGOffloadingPolicy(
            scenario=scenario,
            node_order=node_order,
            global_node_order=node_order,
            state_feature_mode=str(args.ddpg_state_feature_mode),
            task_embedding_dim=args.ddpg_task_embed_dim,
            hidden_dim=int(args.ddpg_hidden_dim),
            actor_lr=float(args.ddpg_actor_lr),
            critic_lr=float(args.ddpg_critic_lr),
            gamma=float(args.ddpg_gamma),
            tau=float(args.ddpg_tau),
            noise_std=float(args.ddpg_noise_std),
            noise_min=float(args.ddpg_noise_min),
            noise_decay=float(args.ddpg_noise_decay),
            batch_size=int(args.ddpg_batch_size),
            memory_size=int(args.ddpg_memory_size),
            pending_load_penalty=float(args.ddpg_pending_load_penalty),
            actor_update_delay=int(args.ddpg_actor_update_delay),
            deterministic=ddpg_deterministic,
            device=args.device,
        )

    # D3QN cache policy: 跨 episode 持续训练（共享网络参数与经验回放）
    cache_policy = D3QNCachePolicy(
        n_lstm_step=int(args.window_size),
        batch_size=64,
        memory_size=5000,
        lr=float(args.D3QN_lr),
        centralized=True,
        num_nodes=len(cache_nodes),
    )

    def _warm_start_offload_checkpoints(ckpt_dir: Optional[str], policies: Dict[str, DDPGOffloadingPolicy]) -> None:
        if not ckpt_dir:
            return
        p = Path(str(ckpt_dir))
        if not p.exists():
            print(f"[WARN] warm-start ckpt path not found: {p}")
            return
        files_to_search = [p] if p.is_file() else sorted([f for f in p.iterdir() if f.is_file()])
        for agent_name, policy_obj in policies.items():
            found = None
            for f in files_to_search:
                if f.suffix.lower() in {".pt", ".pth"} and f.name.startswith(f"ddpg_offload_{agent_name}"):
                    found = f
                    break
            if found is None:
                for f in files_to_search:
                    if f.suffix.lower() in {".pt", ".pth"} and str(agent_name) in f.name:
                        found = f
                        break
            if found is None:
                print(f"[WARN] warm-start checkpoint for agent {agent_name} not found in {p}")
                continue
            try:
                policy_obj.load(str(found))
                policy_obj.pending_load_penalty = float(args.ddpg_pending_load_penalty)
                print(f"[WARM] Loaded DDPG checkpoint for agent {agent_name} from {found}")
            except Exception as e:
                print(f"[WARN] failed to warm-start {agent_name} from {found}: {e}")

    _warm_start_offload_checkpoints(args.ddpg_warm_start_ckpt_dir, policies_by_agent)

    model_dir = PROJECT_ROOT / "examples" / "DAG_examples" / "HJSSORA_DDPG" / 'NumberOfTDs' / f"{args.nodes}Nodes_{args.wireless_nodes}WirelessNodes_ddpglr_{args.ddpg_actor_lr}_d3qnlr_{args.D3QN_lr}" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    best_weighted_metric = float("inf")
    best_episode_idx = -1

    m2 = AvgLatency()

    for episode in range(args.episodes):
        print(f"\n=== Episode {episode + 1}/{args.episodes} ===")

        current_event_cpu_reuse_factor = _resolve_event_cpu_reuse_factor(
            start_factor=event_cpu_reuse_factor_start,
            end_factor=event_cpu_reuse_factor_final,
            episode_index=int(episode),
            ramp_end_episode=event_cpu_reuse_factor_final_episode,
        )
        print(f"[Env] episode_event_cpu_reuse_factor={current_event_cpu_reuse_factor:.4f}")

        env = create_env(
            scenario,
            enable_logging=VERBOSE,
            compute_allocation_mode=compute_mode,
            event_cpu_reuse_factor=current_event_cpu_reuse_factor,
        )

        # Optional: auto-load pretrained service dependency GAT and encode slot graphs in run_episode.
        ckpt_path = Path(str(args.pretrained_service_gat))
        should_try_encode = bool(args.encode_service_graphs) or ckpt_path.exists()
        service_seq_encoder: Optional[ServiceDependencySequenceEncoder] = None
        if should_try_encode:
            try:
                encoder = load_pretrained_service_dependency_gat_encoder(str(ckpt_path), device=args.device)
                service_seq_encoder = ServiceDependencySequenceEncoder(
                    graph_encoder=encoder,
                    window_size=int(args.window_size),
                    lstm_hidden_dim=128,
                    lstm_layers=1,
                    dropout=0.0,
                    device=args.device,
                )
            except Exception as e:
                print(f"[ServiceGAT] skip (failed to init encoder): {e}")

        episode_seed = int(args.seed) + int(episode)
        if args.task_arrival_prob_start is None:
            current_task_arrival_prob = float(args.task_arrival_prob)
        else:
            ramp_end = max(1, int(args.task_arrival_prob_final_episode))
            progress = min(1.0, float(episode + 1) / float(ramp_end))
            current_task_arrival_prob = float(args.task_arrival_prob_start) + (
                float(args.task_arrival_prob) - float(args.task_arrival_prob_start)
            ) * progress
            current_task_arrival_prob = max(0.0, min(1.0, current_task_arrival_prob))
        if args.task_arrival_prob_start is not None:
            print(f"[Curriculum] episode_task_arrival_prob={current_task_arrival_prob:.4f}")
        if episode == 6:
            train_policy = True
        else:
            train_policy = (int(episode) + 1) % int(args.ddpg_update_every) == 0
        filtered_task_info, summary, slot_service_dependency_graphs, slot_service_state_by_slot = run_episode(
            env=env,
            scenario=scenario,
            dag_templates=dag_templates,
            policy=policies_by_agent,
            seed=episode_seed,
            task_arrival_prob=float(current_task_arrival_prob),
            num_slots=int(args.num_slots),
            time_step=args.time_step,
            max_steps=int(args.max_steps),
            train_policy=train_policy,
            service_seq_encoder=service_seq_encoder,
            cache_policy=cache_policy,
            cache_train_freq=int(args.cache_train_freq),
            cache_update_every=int(args.cache_update_every),
            ddpg_updates_per_episode=int(args.ddpg_updates_per_episode),
            app_ddl=float(args.app_ddl),
            energy_norm_ref=float(args.energy_norm_ref),
        )


        print(
            f"AppsCreated={summary['apps_created']}, TasksCreated={summary['tasks_created']}, "
            f"Completed={summary['completed']}, Failed={summary['failed']}, "
            f"DAG Makespan(S) (count={summary['dag_makespan_count']}): "
            f"min={summary['dag_makespan_min']:.4f}, avg={summary['dag_makespan_avg']:.4f}, max={summary['dag_makespan_max']:.4f}, "
            # f"AvgLatency={m2.eval(filtered_task_info):.4f},"
            f"AppSuccessRate={summary['app_success_rate']:.4f}, "
            f"Weighted_MakeSpan_Energy={summary['Weighted_MakeSpan_Energy']:.4f}, "
            f"Weighted_MakeSpan_Energy_TD={summary['Weighted_MakeSpan_Energy_TD']:.4f}, \n"
            f"CacheRewardAvg={summary['cache_reward_avg']:.4f}, CacheHitRateAvg={summary['cache_hit_rate_avg']:.4f}, CacheFetchCostAvg={summary['cache_fetch_cost_avg']:.4f},\n"
            f"Energy(J) (total={summary['app_energy_total']:.2f}, avg={summary['app_energy_avg']:.6f}, ExeAvg={summary['app_exe_energy_avg']:.6f}, TransAvg={summary['app_trans_energy_avg']:.6f})"
            )
        print(f"[Load] tasks_by_node={summary['tasks_by_node']}")
        _log(f"SimNow={summary['simulation_now']:.2f}")
        episode_summaries.append(_attach_export_metadata({
            "episode": int(episode),
            "event_cpu_reuse_factor": float(current_event_cpu_reuse_factor),
            "num_slots": int(summary["num_slots"]),
            "completed_dags": int(summary["dag_makespan_count"]),
            "completed_tasks": int(summary["completed"]),
            "Weighted_MakeSpan_Energy": float(summary['Weighted_MakeSpan_Energy']),
            "Weighted_MakeSpan_Energy_TD": float(summary['Weighted_MakeSpan_Energy_TD']),
            "dag_makespan_avg(S)": float(summary["dag_makespan_avg"]),
            "energy_norm_ref": float(summary["energy_norm_ref"]),
            "app_success_rate": float(summary["app_success_rate"]),
            "app_energy_total(J)": float(summary["app_energy_total"]),
            "app_energy_avg(J)": float(summary["app_energy_avg"]),
            "app_exe_energy_avg(J)": float(summary["app_exe_energy_avg"]),
            "app_trans_energy_avg(J)": float(summary["app_trans_energy_avg"]),
            "cache_hit_rate_avg": float(summary["cache_hit_rate_avg"]),
            "tasks_by_node": summary["tasks_by_node"],
        }, export_metadata))


        current_weighted_metric = float(summary["Weighted_MakeSpan_Energy"])
        current_Energy = float(summary["app_energy_total"])
        current_makespan = float(summary["dag_makespan_avg"])
        if math.isfinite(current_weighted_metric) and current_weighted_metric < best_weighted_metric:
        #if math.isfinite(current_weighted_metric) and current_Energy <= 23 and current_makespan <= 4 and current_weighted_metric < best_weighted_metric:
            best_weighted_metric = current_weighted_metric
            best_episode_idx = int(episode)
            print(
                    f"[BEST] New best episode={best_episode_idx + 1}, "
                    f"Weighted_MakeSpan_Energy={best_weighted_metric:.6f}; saving models..."
            )
            for agent_name, agent_policy in policies_by_agent.items():
                    ddpg_path = model_dir / f"ddpg_offload_{agent_name}_ddpglr_{args.ddpg_actor_lr}_best.pt"
                    agent_policy.save(str(ddpg_path))
            if cache_policy is not None:
                    d3qn_path = model_dir / f"d3qn_cache_d3qnlr_{args.D3QN_lr}_best.pt"
                    cache_policy.save(str(d3qn_path))

        env.close()

    if best_episode_idx >= 0:
        print(
            f"[BEST] Final best episode={best_episode_idx + 1}, "
            f"Weighted_MakeSpan_Energy={best_weighted_metric:.6f}, "
            f"models saved in: {model_dir}"
        )
    else:
        print("[BEST] No valid finite Weighted_MakeSpan_Energy found; best-model files were not updated.")

    csv_path, png_path = _save_and_plot_episode_summaries(
        episode_summaries=episode_summaries,
        episodes=int(args.episodes),
        arrival_prob=float(args.task_arrival_prob),
        d3qn_lr=float(args.D3QN_lr),
        ddpg_lr=float(args.ddpg_actor_lr),
        nodes=args.nodes,
        wireless_nodes=args.wireless_nodes,
        out_dir=PROJECT_ROOT / "examples" / "DAG_examples" / "HJSSORA_DDPG" / 'NumberOfTDs' / f"{args.nodes}Nodes_{args.wireless_nodes}WirelessNodes_ddpglr_{args.ddpg_actor_lr}_d3qnlr_{args.D3QN_lr}",
        export_metadata=export_metadata,
    )

    print(f"[SAVE] Episode summary CSV: {csv_path}")
    print(f"[SAVE] Episode curves PNG: {png_path}")

if __name__ == "__main__":
    main()
