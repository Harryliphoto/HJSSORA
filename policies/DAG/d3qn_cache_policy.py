"""D3QN-based cache policy (binary action per service).

Design assumptions
------------------
- Action granularity: per time-slot, per node, output a binary vector indicating
  whether to cache each service.
- State: [cache_capacity, cache_utilization, cache_service_multi_hot]
- History: a sequence of state vectors (length = n_lstm_step)
- Capacity overflow handling: keep services by descending "benefit" scores.

This policy is intended for the RayCloudSim demo10_dag scenario and follows
D3QN-style updates (Dueling + Double Q).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from core.GlobalParameter import GlobalParameter


@dataclass
class CacheTransition:
    state: np.ndarray
    lstm_state: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    next_state: np.ndarray
    next_lstm_state: np.ndarray
    done: bool


@dataclass
class CacheTransitionGlobal:
    state: np.ndarray
    lstm_state: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    next_state: np.ndarray
    next_lstm_state: np.ndarray
    done: bool


class DuelingD3QNNet(nn.Module):
    def __init__(
        self,
        *,
        obs_dim: int,
        n_services: int,
        lstm_input_dim: int,
        lstm_hidden_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.n_services = n_services
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.fc1 = nn.Linear(obs_dim + lstm_hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Dueling heads: output per-service 2-action Q (0: not cache, 1: cache)
        self.value = nn.Linear(hidden_dim, 1)
        self.advantage = nn.Linear(hidden_dim, n_services * 2)

        self.act = nn.ReLU()

    def forward(self, obs: torch.Tensor, lstm_seq: torch.Tensor) -> torch.Tensor:
        """Return Q-values of shape (B, n_services, 2)."""
        # lstm_seq: (B, T, lstm_input_dim)
        lstm_out, _ = self.lstm(lstm_seq)
        lstm_last = lstm_out[:, -1, :]

        x = torch.cat([obs, lstm_last], dim=-1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))

        v = self.value(x)  # (B, 1)
        a = self.advantage(x).view(-1, self.n_services, 2)  # (B, S, 2)
        q = v.unsqueeze(1) + (a - a.mean(dim=-1, keepdim=True))
        return q


class CentralizedDuelingD3QNNet(nn.Module):
    def __init__(
        self,
        *,
        obs_dim: int,
        n_nodes: int,
        n_services: int,
        lstm_input_dim: int,
        lstm_hidden_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.n_nodes = n_nodes
        self.n_services = n_services
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.fc1 = nn.Linear(obs_dim + lstm_hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.value = nn.Linear(hidden_dim, 1)
        self.advantage = nn.Linear(hidden_dim, n_nodes * n_services * 2)

        self.act = nn.ReLU()

    def forward(self, obs: torch.Tensor, lstm_seq: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(lstm_seq)
        lstm_last = lstm_out[:, -1, :]

        x = torch.cat([obs, lstm_last], dim=-1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))

        v = self.value(x)
        a = self.advantage(x).view(-1, self.n_nodes, self.n_services, 2)
        q = v.view(-1, 1, 1, 1) + (a - a.mean(dim=-1, keepdim=True))
        return q


class D3QNCachePolicy:
    """D3QN cache policy for per-node binary caching decisions."""

    def __init__(
        self,
        *,
        service_categories: Optional[Sequence[str]] = None,
        service_sizes: Optional[Dict[str, float]] = None,
        max_cache_capacity: Optional[float] = None,
        lr: float = 2e-5,
        gamma: float = 0.95,
        epsilon: float = 0.1,
        epsilon_increment: float = 1e-4,
        epsilon_max: float = 0.95,
        batch_size: int = 64,
        memory_size: int = 5000,
        replace_target_iter: int = 200,
        n_lstm_step: int = 10,
        lstm_hidden_dim: int = 64,
        hidden_dim: int = 128,
        device: Optional[str] = None,
        centralized: bool = False,
        num_nodes: Optional[int] = None,
    ) -> None:
        self.service_categories = list(
            service_categories
            if service_categories is not None
            else GlobalParameter.get_default_service_categories()
        )
        self.service_sizes = (
            service_sizes if service_sizes is not None else GlobalParameter.get_service_sizes()
        )
        self.n_services = len(self.service_categories)
        self.max_cache_capacity = max_cache_capacity

        # State: [capacity, utilization] + deployed_multi_hot + request_ratio + miss_ratio
        self.obs_dim = 2 + 3 * self.n_services
        self.lstm_input_dim = self.obs_dim

        self._capacity_scale = float(max_cache_capacity) if max_cache_capacity is not None else 0.0

        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_increment = epsilon_increment
        self.epsilon_max = epsilon_max
        self.batch_size = batch_size
        self.memory_size = memory_size
        self.replace_target_iter = replace_target_iter
        self.n_lstm_step = n_lstm_step
        self.learn_step_counter = 0

        self.device = torch.device(device if device else "cpu")

        self.centralized = bool(centralized)
        self.num_nodes = int(num_nodes) if num_nodes is not None else None

        self.eval_net = DuelingD3QNNet(
            obs_dim=self.obs_dim,
            n_services=self.n_services,
            lstm_input_dim=self.lstm_input_dim,
            lstm_hidden_dim=lstm_hidden_dim,
            hidden_dim=hidden_dim,
        ).to(self.device)
        self.target_net = DuelingD3QNNet(
            obs_dim=self.obs_dim,
            n_services=self.n_services,
            lstm_input_dim=self.lstm_input_dim,
            lstm_hidden_dim=lstm_hidden_dim,
            hidden_dim=hidden_dim,
        ).to(self.device)

        self.optimizer = optim.Adam(self.eval_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss(reduction="none")

        self.global_eval_net: Optional[CentralizedDuelingD3QNNet] = None
        self.global_target_net: Optional[CentralizedDuelingD3QNNet] = None
        self.global_optimizer: Optional[optim.Optimizer] = None
        self._global_history: Deque[np.ndarray] = deque(maxlen=self.n_lstm_step)
        self._global_replay: Deque[CacheTransitionGlobal] = deque(maxlen=self.memory_size)

        # Per-node LSTM history
        self._history: Dict[str, Deque[np.ndarray]] = {}

        # Replay buffer
        self._replay: Deque[CacheTransition] = deque(maxlen=self.memory_size)

        # External context: recent requests and misses from simulator
        self._latest_request_counts: Dict[str, Dict[str, float]] = {}
        self._latest_miss_counts: Dict[str, Dict[str, float]] = {}

        # Sync target at init
        self._sync_target()

        if self.centralized and self.num_nodes is not None:
            self._init_global_nets(self.num_nodes)

    def _init_global_nets(self, num_nodes: int) -> None:
        self.num_nodes = int(num_nodes)
        obs_dim_global = self.obs_dim * self.num_nodes
        self.global_eval_net = CentralizedDuelingD3QNNet(
            obs_dim=obs_dim_global,
            n_nodes=self.num_nodes,
            n_services=self.n_services,
            lstm_input_dim=obs_dim_global,
            lstm_hidden_dim=self.eval_net.lstm.hidden_size,
            hidden_dim=self.eval_net.fc1.out_features,
        ).to(self.device)
        self.global_target_net = CentralizedDuelingD3QNNet(
            obs_dim=obs_dim_global,
            n_nodes=self.num_nodes,
            n_services=self.n_services,
            lstm_input_dim=obs_dim_global,
            lstm_hidden_dim=self.eval_net.lstm.hidden_size,
            hidden_dim=self.eval_net.fc1.out_features,
        ).to(self.device)
        self.global_optimizer = optim.Adam(self.global_eval_net.parameters(), lr=self.optimizer.param_groups[0]["lr"])
        self._sync_global_target()

    def _sync_global_target(self) -> None:
        if self.global_eval_net is not None and self.global_target_net is not None:
            self.global_target_net.load_state_dict(self.global_eval_net.state_dict())

    def save(self, file_path: str) -> None:
        payload = {
            "eval_net": self.eval_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": {
                "n_services": self.n_services,
                "obs_dim": self.obs_dim,
                "lstm_input_dim": self.lstm_input_dim,
                "n_lstm_step": self.n_lstm_step,
                "hidden_dim": self.eval_net.fc1.out_features,
                "lstm_hidden_dim": self.eval_net.lstm.hidden_size,
                "centralized": self.centralized,
                "num_nodes": self.num_nodes,
            },
        }
        if self.global_eval_net is not None and self.global_target_net is not None:
            payload["global_eval_net"] = self.global_eval_net.state_dict()
            payload["global_target_net"] = self.global_target_net.state_dict()
        if self.global_optimizer is not None:
            payload["global_optimizer"] = self.global_optimizer.state_dict()
        torch.save(payload, file_path)

    # ---------------------- State helpers ----------------------
    def _service_index(self) -> Dict[str, int]:
        return {s: i for i, s in enumerate(self.service_categories)}

    def _normalize_service_counter(self, service_counter: Optional[Dict[str, Union[int, float]]]) -> np.ndarray:
        vec = np.zeros(self.n_services, dtype=np.float32)
        if not service_counter:
            return vec
        idx = self._service_index()
        for svc, val in service_counter.items():
            s = str(svc)
            if s not in idx:
                continue
            try:
                vec[idx[s]] = max(0.0, float(val))
            except Exception:
                continue
        total = float(vec.sum())
        if total > 0:
            vec = vec / total
        return vec

    def set_request_context(
        self,
        request_counts_by_node: Optional[Dict[str, Dict[str, Union[int, float]]]],
        cache_indicator_by_node: Optional[Dict[str, Dict[str, int]]] = None,
    ) -> None:
        self._latest_request_counts = {
            str(node_name): {
                str(svc): float(max(0.0, float(cnt)))
                for svc, cnt in dict(per_node).items()
            }
            for node_name, per_node in (request_counts_by_node or {}).items()
        }

        if cache_indicator_by_node is None:
            self._latest_miss_counts = {}
            return

        miss_counts: Dict[str, Dict[str, float]] = {}
        for node_name, per_node in self._latest_request_counts.items():
            indicator = dict(cache_indicator_by_node.get(str(node_name), {}))
            miss_counts[str(node_name)] = {}
            for svc, cnt in per_node.items():
                y_mk = int(indicator.get(str(svc), 0))
                miss_counts[str(node_name)][str(svc)] = float(cnt) * float(1 - y_mk)
        self._latest_miss_counts = miss_counts

    def build_state(self, node) -> np.ndarray:
        """Build state vector [capacity, utilization, deployed, request_ratio, miss_ratio]."""
        cap = float(node.service_cache_capacity or 0.0)
        used = float(node.used_service_cache or 0.0)
        util = used / cap if cap > 0 else 0.0

        self._capacity_scale = max(self._capacity_scale, cap, 1.0)
        cap_norm = cap / float(self._capacity_scale)

        multi_hot = np.zeros(self.n_services, dtype=np.float32)
        idx = self._service_index()
        for svc in node.deployed_services.keys():
            if svc in idx:
                multi_hot[idx[svc]] = 1.0

        node_name = str(getattr(node, "name", ""))
        req_ratio = self._normalize_service_counter(self._latest_request_counts.get(node_name, {}))
        miss_ratio = self._normalize_service_counter(self._latest_miss_counts.get(node_name, {}))

        state = np.concatenate([
            np.array([cap_norm, util], dtype=np.float32),
            multi_hot,
            req_ratio,
            miss_ratio,
        ])
        return state

    def _get_history(self, node_name: str) -> np.ndarray:
        if node_name not in self._history:
            self._history[node_name] = deque(maxlen=self.n_lstm_step)
            for _ in range(self.n_lstm_step):
                self._history[node_name].append(np.zeros(self.obs_dim, dtype=np.float32))
        return np.stack(list(self._history[node_name]), axis=0)

    def _get_global_history(self) -> np.ndarray:
        if len(self._global_history) < self.n_lstm_step:
            while len(self._global_history) < self.n_lstm_step:
                if self.num_nodes is None:
                    break
                self._global_history.append(np.zeros(self.obs_dim * self.num_nodes, dtype=np.float32))
        return np.stack(list(self._global_history), axis=0) if self._global_history else np.zeros((self.n_lstm_step, self.obs_dim * (self.num_nodes or 1)), dtype=np.float32)

    def update_history(self, node_name: str, state: np.ndarray) -> None:
        if node_name not in self._history:
            self._history[node_name] = deque(maxlen=self.n_lstm_step)
        self._history[node_name].append(state.astype(np.float32))

    def update_global_history(self, state: np.ndarray) -> None:
        self._global_history.append(state.astype(np.float32))

    def build_global_state(self, nodes: Sequence) -> np.ndarray:
        if self.num_nodes is None:
            self.num_nodes = len(nodes)
        states = [self.build_state(node) for node in nodes]
        return np.concatenate(states, axis=0)

    # ---------------------- Action helpers ----------------------
    def _q_scores(self, state: np.ndarray, lstm_state: np.ndarray) -> np.ndarray:
        obs = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        seq = torch.tensor(lstm_state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q = self.eval_net(obs, seq)  # (1, S, 2)
        return q.squeeze(0).cpu().numpy()

    def _global_q_scores(self, state: np.ndarray, lstm_state: np.ndarray) -> np.ndarray:
        if self.global_eval_net is None:
            self._init_global_nets(self.num_nodes or 0)
        obs = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        seq = torch.tensor(lstm_state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q = self.global_eval_net(obs, seq)  # (1, N, S, 2)
        return q.squeeze(0).cpu().numpy()

    def _service_scores_from_q(self, q_scores: np.ndarray) -> np.ndarray:
        """Convert per-service Q-values to a scalar score used for ranking.

        Score definition: Q(cache=1) - Q(cache=0).
        """
        return (q_scores[:, 1] - q_scores[:, 0]).astype(np.float32)

    def _build_action_by_score_until_full(
        self,
        scores: np.ndarray,
        capacity: float,
    ) -> np.ndarray:
        """Greedily cache services by descending score until capacity is exhausted.

        Notes
        -----
        - This ignores the old binary argmax action and directly uses ranking.
        - Services with non-positive size are skipped.
        - To maximize fill tendency, all services are considered (including negative scores).
        """
        action = np.zeros(self.n_services, dtype=np.int64)
        if capacity <= 0:
            return action

        ranked_indices = sorted(range(self.n_services), key=lambda i: float(scores[i]), reverse=True)
        used = 0.0
        for idx in ranked_indices:
            svc = self.service_categories[idx]
            size = float(self.service_sizes.get(svc, 0.0))
            if size <= 0:
                continue
            if used + size <= capacity:
                action[idx] = 1
                used += size
        return action

    def _select_action_from_state(
        self,
        state: np.ndarray,
        lstm_state: np.ndarray,
        capacity: float,
    ) -> np.ndarray:
        q_scores = self._q_scores(state, lstm_state)
        if random.random() < self.epsilon:
            scores = np.random.uniform(low=-1.0, high=1.0, size=self.n_services).astype(np.float32)
        else:
            scores = self._service_scores_from_q(q_scores)
        return self._build_action_by_score_until_full(scores, capacity)

    def select_actions(self, nodes: Sequence) -> List[Tuple]:
        """Return per-node cache decisions in one call.

        Returns a list of tuples: (node, state_vec, lstm_hist, action_vec)
        """
        records: List[Tuple] = []
        for node in nodes:
            state = self.build_state(node)
            lstm_state = self._get_history(node.name)
            cap = float(node.service_cache_capacity or 0.0)
            action = self._select_action_from_state(state, lstm_state, cap)
            records.append((node, state, lstm_state, action))
        return records

    def select_actions_global(self, nodes: Sequence) -> Dict[str, object]:
        if not nodes:
            return {"nodes": [], "state": None, "lstm_state": None, "actions": []}
        if self.num_nodes is None:
            self.num_nodes = len(nodes)
        if self.global_eval_net is None:
            self._init_global_nets(self.num_nodes)

        global_state = self.build_global_state(nodes)
        global_lstm = self._get_global_history()
        q_scores = self._global_q_scores(global_state, global_lstm)

        actions: List[np.ndarray] = []
        for node_idx, node in enumerate(nodes):
            node_q = q_scores[node_idx]
            if random.random() < self.epsilon:
                scores = np.random.uniform(low=-1.0, high=1.0, size=self.n_services).astype(np.float32)
            else:
                scores = self._service_scores_from_q(node_q)
            cap = float(node.service_cache_capacity or 0.0)
            action = self._build_action_by_score_until_full(scores, cap)
            actions.append(action)

        return {
            "nodes": list(nodes),
            "state": global_state,
            "lstm_state": global_lstm,
            "actions": actions,
        }

    def select_action(self, node) -> np.ndarray:
        """Return binary action vector (length = n_services)."""
        state = self.build_state(node)
        lstm_state = self._get_history(node.name)
        cap = float(node.service_cache_capacity or 0.0)
        return self._select_action_from_state(state, lstm_state, cap)

    def apply_action(self, node, action: np.ndarray) -> None:
        """Apply cache action to a node (deploy/evict)."""
        desired = set(
            svc for svc, bit in zip(self.service_categories, action) if int(bit) == 1
        )
        current = set(node.deployed_services.keys())

        # Evict unneeded
        for svc in current - desired:
            node.evict(svc)

        # Deploy desired
        for svc in desired - current:
            size = float(self.service_sizes.get(svc, 0.0))
            # If cannot accommodate, try evicting low-benefit ones (capacity pruned already)
            node.deploy(svc, size)

    # ---------------------- Replay & training ----------------------
    def store_transition(
        self,
        *,
        state: np.ndarray,
        lstm_state: np.ndarray,
        action: np.ndarray,
        reward: Union[float, np.ndarray, Sequence[float]],
        next_state: np.ndarray,
        next_lstm_state: np.ndarray,
        done: bool,
    ) -> None:
        reward_vec = self._normalize_reward_vector(reward)
        self._replay.append(
            CacheTransition(
                state=state,
                lstm_state=lstm_state,
                action=action,
                reward=reward_vec,
                next_state=next_state,
                next_lstm_state=next_lstm_state,
                done=bool(done),
            )
        )

    def store_transition_global(
        self,
        *,
        state: np.ndarray,
        lstm_state: np.ndarray,
        action: np.ndarray,
        reward: Union[float, np.ndarray],
        next_state: np.ndarray,
        next_lstm_state: np.ndarray,
        done: bool,
    ) -> None:
        reward_mat = self._normalize_global_reward(reward)
        self._global_replay.append(
            CacheTransitionGlobal(
                state=state,
                lstm_state=lstm_state,
                action=action,
                reward=reward_mat,
                next_state=next_state,
                next_lstm_state=next_lstm_state,
                done=bool(done),
            )
        )

    def _normalize_reward_vector(self, reward: Union[float, np.ndarray, Sequence[float]]) -> np.ndarray:
        if isinstance(reward, (int, float, np.floating, np.integer)):
            return np.full((self.n_services,), float(reward), dtype=np.float32)
        arr = np.asarray(reward, dtype=np.float32).reshape(-1)
        if arr.size == self.n_services:
            return arr.astype(np.float32)
        if arr.size == 1:
            return np.full((self.n_services,), float(arr.item()), dtype=np.float32)
        out = np.zeros((self.n_services,), dtype=np.float32)
        length = min(self.n_services, int(arr.size))
        out[:length] = arr[:length]
        return out

    def _normalize_global_reward(self, reward: Union[float, np.ndarray]) -> np.ndarray:
        n_nodes = int(self.num_nodes or 0)
        if n_nodes <= 0:
            return np.zeros((0, self.n_services), dtype=np.float32)
        if isinstance(reward, (int, float, np.floating, np.integer)):
            return np.full((n_nodes, self.n_services), float(reward), dtype=np.float32)
        arr = np.asarray(reward, dtype=np.float32)
        if arr.ndim == 2 and arr.shape == (n_nodes, self.n_services):
            return arr.astype(np.float32)
        if arr.ndim == 1 and arr.size == self.n_services:
            return np.tile(arr.reshape(1, self.n_services), (n_nodes, 1)).astype(np.float32)
        if arr.ndim == 1 and arr.size == n_nodes:
            return np.tile(arr.reshape(n_nodes, 1), (1, self.n_services)).astype(np.float32)
        if arr.size == 1:
            return np.full((n_nodes, self.n_services), float(arr.item()), dtype=np.float32)
        flat = arr.reshape(-1)
        out = np.zeros((n_nodes, self.n_services), dtype=np.float32)
        length = min(out.size, flat.size)
        out.reshape(-1)[:length] = flat[:length]
        return out

    def _sync_target(self) -> None:
        self.target_net.load_state_dict(self.eval_net.state_dict())

    def learn(self) -> Optional[float]:
        if len(self._replay) < self.batch_size:
            return None

        batch = random.sample(self._replay, self.batch_size)

        state = torch.tensor(
            np.stack([b.state for b in batch], axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        lstm_state = torch.tensor(
            np.stack([b.lstm_state for b in batch], axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        action = torch.tensor(
            np.stack([b.action for b in batch], axis=0),
            dtype=torch.long,
            device=self.device,
        )  # (B, S)
        reward = torch.tensor(
            np.stack([b.reward for b in batch], axis=0),
            dtype=torch.float32,
            device=self.device,
        )  # (B, S)
        next_state = torch.tensor(
            np.stack([b.next_state for b in batch], axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        next_lstm_state = torch.tensor(
            np.stack([b.next_lstm_state for b in batch], axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        done = torch.tensor(
            np.array([b.done for b in batch], dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )  # (B,)

        q_eval = self.eval_net(state, lstm_state)  # (B, S, 2)
        q_next = self.target_net(next_state, next_lstm_state)  # (B, S, 2)

        # Double Q: select actions using eval_net on next_state
        q_eval_next = self.eval_net(next_state, next_lstm_state)  # (B, S, 2)
        best_next_action = torch.argmax(q_eval_next, dim=-1, keepdim=True)  # (B, S, 1)
        q_next_best = torch.gather(q_next, dim=-1, index=best_next_action).squeeze(-1)  # (B, S)

        # Build targets: service-level rewards for finer credit assignment
        target = reward + (1.0 - done.unsqueeze(1)) * self.gamma * q_next_best

        # Q values for chosen actions
        q_eval_action = torch.gather(q_eval, dim=-1, index=action.unsqueeze(-1)).squeeze(-1)  # (B, S)

        loss = self.criterion(q_eval_action, target).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Update epsilon
        if self.epsilon < self.epsilon_max:
            self.epsilon += self.epsilon_increment

        # Sync target
        self.learn_step_counter += 1
        if self.learn_step_counter % self.replace_target_iter == 0:
            self._sync_target()

        return float(loss.item())

    def learn_global(self) -> Optional[float]:
        if self.global_eval_net is None or self.global_target_net is None:
            return None
        if len(self._global_replay) < self.batch_size:
            return None

        batch = random.sample(self._global_replay, self.batch_size)
        state = torch.tensor(
            np.stack([b.state for b in batch], axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        lstm_state = torch.tensor(
            np.stack([b.lstm_state for b in batch], axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        action = torch.tensor(
            np.stack([b.action for b in batch], axis=0),
            dtype=torch.long,
            device=self.device,
        )  # (B, N, S)
        reward = torch.tensor(
            np.stack([b.reward for b in batch], axis=0),
            dtype=torch.float32,
            device=self.device,
        )  # (B, N, S)
        next_state = torch.tensor(
            np.stack([b.next_state for b in batch], axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        next_lstm_state = torch.tensor(
            np.stack([b.next_lstm_state for b in batch], axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        done = torch.tensor(
            np.array([b.done for b in batch], dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )

        q_eval = self.global_eval_net(state, lstm_state)  # (B, N, S, 2)
        q_next = self.global_target_net(next_state, next_lstm_state)  # (B, N, S, 2)
        q_eval_next = self.global_eval_net(next_state, next_lstm_state)
        best_next_action = torch.argmax(q_eval_next, dim=-1, keepdim=True)  # (B, N, S, 1)
        q_next_best = torch.gather(q_next, dim=-1, index=best_next_action).squeeze(-1)  # (B, N, S)

        target = reward + (1.0 - done.view(-1, 1, 1)) * self.gamma * q_next_best
        q_eval_action = torch.gather(q_eval, dim=-1, index=action.unsqueeze(-1)).squeeze(-1)  # (B, N, S)

        loss = self.criterion(q_eval_action, target).mean()

        if self.global_optimizer is None:
            return None
        self.global_optimizer.zero_grad()
        loss.backward()
        self.global_optimizer.step()

        if self.epsilon < self.epsilon_max:
            self.epsilon += self.epsilon_increment

        self.learn_step_counter += 1
        if self.learn_step_counter % self.replace_target_iter == 0:
            self._sync_global_target()

        return float(loss.item())
