"""Discrete SAC offloading policy for ready DAG subtasks.

The agent is intentionally scoped to the offloading decision only. Service
cache feasibility is enforced through masks, and resource allocation remains in
the environment/RAO layer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class _SACTransition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    mask: np.ndarray
    next_mask: np.ndarray
    done: bool


class _ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self._data: deque[_SACTransition] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._data)

    def append(self, item: _SACTransition) -> None:
        self._data.append(item)

    def sample(self, batch_size: int) -> List[_SACTransition]:
        return random.sample(self._data, int(batch_size))


class _MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int, hidden_layers: int) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev_dim = int(input_dim)
        for _ in range(max(1, int(hidden_layers))):
            layers.extend([nn.Linear(prev_dim, int(hidden_dim)), nn.ReLU()])
            prev_dim = int(hidden_dim)
        layers.append(nn.Linear(prev_dim, int(output_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GT_SAC_OffloadingAgent:
    """Masked discrete SAC agent for HJSSORA-GT-SAC offloading.

    Public SAC interface:
    - select_action(state, action_mask, train=True)
    - store_transition(state, action, reward, next_state, next_mask, done)
    - update()
    - save(path), load(path)

    The helper methods ``build_task_state`` and ``select_task_action`` adapt the
    agent to the current HJSSORA DAG scheduling loop.
    """

    is_gt_sac_offloading_agent = True

    def __init__(
        self,
        *,
        scenario,
        node_order: Sequence[str],
        service_categories: Optional[Sequence[str]] = None,
        hidden_dim: int = 128,
        hidden_layers: int = 2,
        lr: float = 1e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float = 0.05,
        automatic_entropy_tuning: bool = True,
        target_entropy_scale: float = 0.55,
        min_alpha: float = 1e-4,
        max_alpha: float = 1.0,
        action_temperature: float = 0.7,
        train_greedy_prob: float = 0.7,
        batch_size: int = 128,
        min_update_size: int = 512,
        replay_size: int = 50000,
        reward_scale: float = 0.1,
        reward_clip: Optional[Tuple[float, float]] = (-10.0, 10.0),
        max_grad_norm: float = 5.0,
        state_clip: float = 10.0,
        time_norm: float = 20.0,
        data_norm_bits: float = 80.0 * 1024.0 * 1024.0,
        workload_norm_cycles: float = 80.0 * 1024.0 * 1024.0 * 1000.0,
        device: Optional[str] = None,
    ) -> None:
        self.scenario = scenario
        self.node_order = self._cloud_last_order(scenario, node_order)
        self.num_actions = len(self.node_order)
        if self.num_actions <= 0:
            raise ValueError("GT-SAC requires at least one offloading action node")

        self.service_categories = [str(s) for s in (service_categories or [])]
        self.service_to_index = {svc: idx for idx, svc in enumerate(self.service_categories)}
        self.hidden_dim = int(hidden_dim)
        self.hidden_layers = int(hidden_layers)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.min_update_size = int(min_update_size)
        self.target_entropy_scale = float(np.clip(target_entropy_scale, 0.05, 1.0))
        self.min_alpha = max(float(min_alpha), 1e-8)
        self.max_alpha = max(float(max_alpha), self.min_alpha)
        self.action_temperature = max(float(action_temperature), 1e-3)
        self.train_greedy_prob = float(np.clip(train_greedy_prob, 0.0, 1.0))
        self.reward_scale = float(reward_scale)
        self.reward_clip = reward_clip
        self.max_grad_norm = float(max_grad_norm)
        self.state_clip = float(state_clip)
        self.time_norm = max(float(time_norm), 1e-6)
        self.data_norm_bits = max(float(data_norm_bits), 1.0)
        self.workload_norm_cycles = max(float(workload_norm_cycles), 1.0)
        self.env = None

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.state_dim = 11 + 4 * self.num_actions
        self.actor = _MLP(self.state_dim, self.num_actions, self.hidden_dim, self.hidden_layers).to(self.device)
        self.critic1 = _MLP(self.state_dim, self.num_actions, self.hidden_dim, self.hidden_layers).to(self.device)
        self.critic2 = _MLP(self.state_dim, self.num_actions, self.hidden_dim, self.hidden_layers).to(self.device)
        self.target_critic1 = _MLP(self.state_dim, self.num_actions, self.hidden_dim, self.hidden_layers).to(self.device)
        self.target_critic2 = _MLP(self.state_dim, self.num_actions, self.hidden_dim, self.hidden_layers).to(self.device)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=float(lr))
        self.critic1_optim = torch.optim.Adam(self.critic1.parameters(), lr=float(lr))
        self.critic2_optim = torch.optim.Adam(self.critic2.parameters(), lr=float(lr))

        self.automatic_entropy_tuning = bool(automatic_entropy_tuning)
        if self.automatic_entropy_tuning:
            self.log_alpha = torch.tensor(math.log(max(float(alpha), 1e-8)), device=self.device, requires_grad=True)
            self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=float(lr))
        else:
            self.log_alpha = torch.tensor(math.log(max(float(alpha), 1e-8)), device=self.device)
            self.alpha_optim = None

        self.replay_buffer = _ReplayBuffer(int(replay_size))
        self.last_update_info: Dict[str, float] = {}

    @staticmethod
    def _cloud_last_order(scenario, node_order: Sequence[str]) -> List[str]:
        nodes = scenario.get_nodes()
        edges = [str(name) for name in node_order if not getattr(nodes.get(str(name)), "is_cloud", False)]
        clouds = [str(name) for name in node_order if getattr(nodes.get(str(name)), "is_cloud", False)]
        return list(edges) + list(clouds)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().clamp(self.min_alpha, self.max_alpha)

    def set_runtime_context(self, *, env=None, train: Optional[bool] = None) -> None:
        self.env = env

    def action_to_node_name(self, action: int) -> str:
        return self.node_order[int(action)]

    def node_name_to_action(self, node_name: Optional[str]) -> int:
        if node_name is None:
            return -1
        try:
            return self.node_order.index(str(node_name))
        except ValueError:
            return -1

    def build_action_mask(self, task, candidates: Sequence[str]) -> np.ndarray:
        candidate_set = {str(name) for name in candidates}
        mask = np.asarray([1.0 if name in candidate_set else 0.0 for name in self.node_order], dtype=np.float32)
        nodes = self.scenario.get_nodes()
        for idx, name in enumerate(self.node_order):
            node = nodes.get(name)
            if node is not None and getattr(node, "is_cloud", False):
                mask[idx] = 1.0
        if not np.any(mask > 0):
            cloud_idx = self._cloud_action_index()
            mask[cloud_idx] = 1.0
        return mask

    def _cloud_action_index(self) -> int:
        nodes = self.scenario.get_nodes()
        for idx, name in enumerate(self.node_order):
            if getattr(nodes.get(name), "is_cloud", False):
                return idx
        return self.num_actions - 1

    def _safe_norm(self, value: float, denom: float, *, log: bool = False) -> float:
        try:
            val = float(value)
        except Exception:
            return 0.0
        if not math.isfinite(val):
            return self.state_clip
        if log:
            val = math.log1p(max(0.0, val))
            denom = math.log1p(max(1.0, float(denom)))
        out = val / max(float(denom), 1e-9)
        return float(np.clip(out, -self.state_clip, self.state_clip))

    def _service_index_norm(self, service: str) -> float:
        service = str(service)
        if service not in self.service_to_index:
            self.service_to_index[service] = len(self.service_to_index)
            self.service_categories.append(service)
        denom = max(1, len(self.service_to_index) - 1)
        return float(self.service_to_index[service] / denom) if denom > 0 else 0.0

    def _task_node_id(self, task):
        return task.application_node_id if getattr(task, "application_node_id", None) is not None else task.id

    def _task_service(self, task) -> str:
        if hasattr(task, "get_service_category"):
            return str(task.get_service_category())
        return str(getattr(task, "service_category", ""))

    def _remaining_critical_work(self, app, task_id) -> float:
        memo: Dict[object, float] = {}

        def visit(node_id) -> float:
            if node_id in memo:
                return memo[node_id]
            task = app.tasks.get(node_id)
            own = 0.0
            if task is not None:
                own = float(getattr(task, "task_size", 0.0) or 0.0) * float(getattr(task, "cycles_per_bit", 0.0) or 0.0)
            best_child = 0.0
            try:
                succs = app.get_successors(node_id)
            except Exception:
                succs = []
            for succ_id in succs:
                best_child = max(best_child, visit(succ_id))
            memo[node_id] = own + best_child
            return memo[node_id]

        return visit(task_id)

    def _key_predecessor_features(self, app, task_id) -> List[float]:
        try:
            preds = app.get_predecessors(task_id)
        except Exception:
            preds = []
        best_task = None
        best_finish = -1.0
        for pred_id in preds:
            pred_task = app.tasks.get(pred_id)
            finish = float(getattr(pred_task, "finish_time", -1.0) or -1.0) if pred_task is not None else -1.0
            if finish > best_finish:
                best_finish = finish
                best_task = pred_task
        if best_task is None:
            return [0.0, 0.0, 0.0, 0.0]
        action_idx = self.node_name_to_action(getattr(best_task, "dst_name", None))
        action_norm = float((action_idx + 1) / max(1, self.num_actions)) if action_idx >= 0 else 0.0
        tr = self._safe_norm(float(getattr(best_task, "trans_time", 0.0) or 0.0), self.time_norm)
        cp = self._safe_norm(float(getattr(best_task, "exe_time", 0.0) or 0.0), self.time_norm)
        fin = self._safe_norm(float(getattr(best_task, "finish_time", 0.0) or 0.0), self.time_norm)
        return [action_norm, tr, cp, fin]

    def _cache_feature(self, service: str) -> List[float]:
        nodes = self.scenario.get_nodes()
        feat: List[float] = []
        for name in self.node_order:
            node = nodes.get(name)
            if node is not None and getattr(node, "is_cloud", False):
                feat.append(1.0)
            elif node is not None and hasattr(node, "has_service"):
                feat.append(1.0 if node.has_service(service) else 0.0)
            else:
                feat.append(0.0)
        return feat

    def _resource_feature(self) -> List[float]:
        nodes = self.scenario.get_nodes()
        feat: List[float] = []
        for name in self.node_order:
            node = nodes.get(name)
            if node is None:
                feat.append(0.0)
                continue
            max_cpu = float(getattr(node, "max_cpu_freq", 0.0) or 0.0)
            free_cpu = float(getattr(node, "free_cpu_freq", max_cpu) or 0.0)
            if max_cpu <= 0:
                feat.append(0.0)
                continue
            active = float(len(getattr(node, "active_tasks", []) or []))
            load_ratio = 1.0 - float(np.clip(free_cpu / max_cpu, 0.0, 1.0))
            feat.append(float(np.clip(load_ratio + 0.05 * math.log1p(active), 0.0, self.state_clip)))
        return feat

    def _transmission_feature(self, task) -> List[float]:
        feat: List[float] = []
        src_name = str(getattr(task, "src_name", "") or "")
        for dst_name in self.node_order:
            tx_time = 0.0
            if self.env is not None and hasattr(self.env, "estimate_task_transmission_time"):
                tx_time = float(self.env.estimate_task_transmission_time(task, src_name, dst_name))
            elif float(getattr(task, "trans_bit_rate", 0.0) or 0.0) > 0:
                tx_time = float(getattr(task, "task_size", 0.0) or 0.0) / float(getattr(task, "trans_bit_rate", 1.0) or 1.0)
            feat.append(self._safe_norm(tx_time, self.time_norm))
        return feat

    def build_task_state(self, task, candidates: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        app = getattr(task, "application", None)
        task_id = self._task_node_id(task)
        service = self._task_service(task)
        mask = self.build_action_mask(task, candidates)

        pred_count = 0
        succ_count = 0
        b_level = 0.0
        key_pred = [0.0, 0.0, 0.0, 0.0]
        if app is not None:
            try:
                pred_count = len(app.get_predecessors(task_id))
                succ_count = len(app.get_successors(task_id))
                b_level = self._remaining_critical_work(app, task_id)
                key_pred = self._key_predecessor_features(app, task_id)
            except Exception:
                pred_count = 0
                succ_count = 0

        now = float(getattr(self.env, "now", 0.0) if self.env is not None else 0.0)
        workload = float(getattr(task, "task_size", 0.0) or 0.0) * float(getattr(task, "cycles_per_bit", 0.0) or 0.0)
        current = [
            self._safe_norm(float(getattr(task, "task_size", 0.0) or 0.0), self.data_norm_bits, log=True),
            self._safe_norm(workload, self.workload_norm_cycles, log=True),
            self._service_index_norm(service),
            self._safe_norm(now, self.time_norm),
            self._safe_norm(float(pred_count), 16.0),
            self._safe_norm(float(succ_count), 16.0),
            self._safe_norm(float(b_level), self.workload_norm_cycles, log=True),
        ]

        state = np.asarray(
            current
            + key_pred
            + self._cache_feature(service)
            + self._resource_feature()
            + self._transmission_feature(task)
            + mask.astype(np.float32).tolist(),
            dtype=np.float32,
        )
        if state.shape[0] != self.state_dim:
            raise ValueError(f"GT-SAC state shape mismatch: got {state.shape[0]}, expected {self.state_dim}")
        state = np.nan_to_num(state, nan=0.0, posinf=self.state_clip, neginf=-self.state_clip)
        state = np.clip(state, -self.state_clip, self.state_clip).astype(np.float32)
        return state, mask.astype(np.float32)

    def _masked_logits(self, states: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        logits = self.actor(states)
        masks_bool = masks.bool()
        if masks_bool.ndim == 1:
            masks_bool = masks_bool.unsqueeze(0)
        invalid_rows = ~masks_bool.any(dim=-1)
        if invalid_rows.any():
            masks_bool[invalid_rows, self._cloud_action_index()] = True
        return logits.masked_fill(~masks_bool, -1e9)

    def _masked_policy(self, states: torch.Tensor, masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self._masked_logits(states, masks)
        probs = torch.softmax(logits, dim=-1)
        log_probs = torch.log(probs.clamp_min(1e-8))
        probs = probs * masks.bool().float()
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return probs, log_probs

    @torch.no_grad()
    def select_action(self, state, action_mask, train: bool = True) -> int:
        state_arr = np.asarray(state, dtype=np.float32).reshape(1, -1)
        mask_arr = np.asarray(action_mask, dtype=np.float32).reshape(1, -1)
        state_tensor = torch.tensor(state_arr, device=self.device, dtype=torch.float32)
        mask_tensor = torch.tensor(mask_arr, device=self.device, dtype=torch.float32)
        logits = self._masked_logits(state_tensor, mask_tensor) / self.action_temperature
        dist = torch.distributions.Categorical(logits=logits)
        if train:
            if random.random() < self.train_greedy_prob:
                action = int(torch.argmax(dist.probs, dim=-1).item())
            else:
                action = int(dist.sample().item())
        else:
            action = int(torch.argmax(dist.probs, dim=-1).item())
        if mask_arr[0, action] <= 0:
            valid = np.flatnonzero(mask_arr[0] > 0)
            action = int(valid[0]) if valid.size else self._cloud_action_index()
        return action

    def select_task_action(self, task, candidates: Sequence[str], train: bool = True):
        state, mask = self.build_task_state(task, candidates)
        action = self.select_action(state, mask, train=train)
        return action, state, mask, self.action_to_node_name(action)

    def store_transition(self, state, action, reward, next_state, next_mask, done, mask=None) -> None:
        reward_value = float(reward) * self.reward_scale
        if self.reward_clip is not None:
            low, high = self.reward_clip
            reward_value = float(np.clip(reward_value, low, high))
        state_arr = np.asarray(state, dtype=np.float32).reshape(-1)
        next_state_arr = np.asarray(next_state, dtype=np.float32).reshape(-1)
        if mask is None:
            mask_arr = state_arr[-self.num_actions :].copy()
        else:
            mask_arr = np.asarray(mask, dtype=np.float32).reshape(-1)
        next_mask_arr = np.asarray(next_mask, dtype=np.float32).reshape(-1)
        self.replay_buffer.append(
            _SACTransition(
                state=state_arr,
                action=int(action),
                reward=reward_value,
                next_state=next_state_arr,
                mask=mask_arr,
                next_mask=next_mask_arr,
                done=bool(done),
            )
        )

    def _batch_tensors(self, batch: Sequence[_SACTransition]):
        states = torch.tensor(np.stack([b.state for b in batch]), device=self.device, dtype=torch.float32)
        actions = torch.tensor([b.action for b in batch], device=self.device, dtype=torch.long).unsqueeze(-1)
        rewards = torch.tensor([b.reward for b in batch], device=self.device, dtype=torch.float32).unsqueeze(-1)
        next_states = torch.tensor(np.stack([b.next_state for b in batch]), device=self.device, dtype=torch.float32)
        masks = torch.tensor(np.stack([b.mask for b in batch]), device=self.device, dtype=torch.float32)
        next_masks = torch.tensor(np.stack([b.next_mask for b in batch]), device=self.device, dtype=torch.float32)
        dones = torch.tensor([b.done for b in batch], device=self.device, dtype=torch.float32).unsqueeze(-1)
        return states, actions, rewards, next_states, masks, next_masks, dones

    def update(self) -> Dict[str, float]:
        if len(self.replay_buffer) < self.min_update_size:
            return {}
        batch = self.replay_buffer.sample(min(self.batch_size, len(self.replay_buffer)))
        states, actions, rewards, next_states, masks, next_masks, dones = self._batch_tensors(batch)

        with torch.no_grad():
            next_probs, next_log_probs = self._masked_policy(next_states, next_masks)
            target_q1 = self.target_critic1(next_states)
            target_q2 = self.target_critic2(next_states)
            target_min_q = torch.min(target_q1, target_q2)
            next_values = (next_probs * (target_min_q - self.alpha.detach() * next_log_probs)).sum(dim=-1, keepdim=True)
            q_target = rewards + self.gamma * (1.0 - dones) * next_values

        q1 = self.critic1(states).gather(1, actions)
        q2 = self.critic2(states).gather(1, actions)
        critic1_loss = F.mse_loss(q1, q_target)
        critic2_loss = F.mse_loss(q2, q_target)

        self.critic1_optim.zero_grad()
        critic1_loss.backward()
        nn.utils.clip_grad_norm_(self.critic1.parameters(), self.max_grad_norm)
        self.critic1_optim.step()

        self.critic2_optim.zero_grad()
        critic2_loss.backward()
        nn.utils.clip_grad_norm_(self.critic2.parameters(), self.max_grad_norm)
        self.critic2_optim.step()

        probs, log_probs = self._masked_policy(states, masks)
        min_q = torch.min(self.critic1(states), self.critic2(states)).detach()
        actor_loss = (probs * (self.alpha.detach() * log_probs - min_q)).sum(dim=-1).mean()

        self.actor_optim.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optim.step()

        alpha_loss_value = torch.tensor(0.0, device=self.device)
        if self.automatic_entropy_tuning and self.alpha_optim is not None:
            valid_counts = masks.sum(dim=-1).clamp_min(1.0)
            target_entropy = (self.target_entropy_scale * torch.log(valid_counts)).detach()
            entropy = -(probs.detach() * log_probs.detach()).sum(dim=-1)
            alpha_loss_value = (self.alpha * (entropy - target_entropy)).mean()
            self.alpha_optim.zero_grad()
            alpha_loss_value.backward()
            self.alpha_optim.step()
            with torch.no_grad():
                self.log_alpha.clamp_(math.log(self.min_alpha), math.log(self.max_alpha))

        self._soft_update(self.target_critic1, self.critic1)
        self._soft_update(self.target_critic2, self.critic2)

        self.last_update_info = {
            "actor_loss": float(actor_loss.detach().cpu().item()),
            "critic1_loss": float(critic1_loss.detach().cpu().item()),
            "critic2_loss": float(critic2_loss.detach().cpu().item()),
            "alpha_loss": float(alpha_loss_value.detach().cpu().item()),
            "alpha": float(self.alpha.detach().cpu().item()),
            "buffer_size": float(len(self.replay_buffer)),
        }
        return dict(self.last_update_info)

    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        with torch.no_grad():
            for target_param, source_param in zip(target.parameters(), source.parameters()):
                target_param.data.mul_(1.0 - self.tau)
                target_param.data.add_(self.tau * source_param.data)

    def get_state_dict(self) -> Dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "target_critic1": self.target_critic1.state_dict(),
            "target_critic2": self.target_critic2.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "config": {
                "node_order": list(self.node_order),
                "service_categories": list(self.service_categories),
                "state_dim": int(self.state_dim),
                "num_actions": int(self.num_actions),
                "target_entropy_scale": float(self.target_entropy_scale),
                "action_temperature": float(self.action_temperature),
                "train_greedy_prob": float(self.train_greedy_prob),
                "reward_scale": float(self.reward_scale),
                "reward_clip": self.reward_clip,
            },
        }

    def save(self, path: str) -> None:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.get_state_dict(), str(file_path))

    def load(self, path: str) -> None:
        payload = torch.load(str(path), map_location=self.device)
        self.actor.load_state_dict(payload["actor"])
        self.critic1.load_state_dict(payload["critic1"])
        self.critic2.load_state_dict(payload["critic2"])
        self.target_critic1.load_state_dict(payload.get("target_critic1", payload["critic1"]))
        self.target_critic2.load_state_dict(payload.get("target_critic2", payload["critic2"]))
        if "log_alpha" in payload:
            with torch.no_grad():
                self.log_alpha.copy_(payload["log_alpha"].to(self.device))
