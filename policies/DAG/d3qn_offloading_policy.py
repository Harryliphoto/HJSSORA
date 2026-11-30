"""D3QN-based offloading policy for RayCloudSim.

Design assumptions
------------------
- Action: discrete, select one node from candidate nodes for each task.
- State: task GAT embedding + node features (CPU, queue info).
- Uses Dueling D3QN (Dueling + Double Q) with ε-greedy exploration.
- Per-agent (ES node) policy instance, each with its own replay buffer.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from core.GlobalParameter import GlobalParameter


@dataclass
class OffloadTransition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class DuelingD3QNOffloadNet(nn.Module):
    """Dueling network for offloading: outputs Q-values for each node action."""

    def __init__(
        self,
        *,
        state_dim: int,
        num_actions: int,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim // 2)
        # Dueling heads
        self.value_head = nn.Linear(hidden_dim // 2, 1)
        self.advantage_head = nn.Linear(hidden_dim // 2, num_actions)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return Q-values of shape (B, num_actions)."""
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        v = self.value_head(x)  # (B, 1)
        a = self.advantage_head(x)  # (B, num_actions)
        q = v + (a - a.mean(dim=-1, keepdim=True))
        return q


class PrioritizedReplayBuffer:
    """Sum-tree-free PER using numpy; sufficient for buffer sizes <= 50k."""

    def __init__(
        self,
        maxlen: int,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 1e-4,
        eps: float = 1e-6,
    ) -> None:
        self.maxlen = int(maxlen)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.beta_increment = float(beta_increment)
        self.eps = float(eps)
        self.buffer: list = []
        self.priorities = np.zeros(self.maxlen, dtype=np.float32)
        self.pos = 0

    def append(self, transition) -> None:
        max_p = self.priorities.max() if len(self.buffer) > 0 else 1.0
        if len(self.buffer) < self.maxlen:
            self.buffer.append(transition)
        else:
            self.buffer[self.pos] = transition
        self.priorities[self.pos] = float(max_p)
        self.pos = (self.pos + 1) % self.maxlen

    def sample(self, batch_size: int):
        n = len(self.buffer)
        raw = self.priorities[:n] ** self.alpha
        probs = raw / raw.sum()
        indices = np.random.choice(n, batch_size, p=probs, replace=False)
        weights = (n * probs[indices]) ** (-self.beta)
        weights = (weights / weights.max()).astype(np.float32)
        self.beta = min(1.0, self.beta + self.beta_increment)
        return [self.buffer[i] for i in indices], indices, weights

    def update_priorities(self, indices, td_errors) -> None:
        for i, e in zip(indices, td_errors):
            self.priorities[i] = float(abs(e)) + self.eps

    def __len__(self) -> int:
        return len(self.buffer)


class D3QNOffloadingPolicy:
    """D3QN offloading policy: per-agent D3QN for task-to-node assignment."""

    def __init__(
        self,
        *,
        scenario,
        node_order: Sequence[str],
        task_embedding_dim: Optional[int] = None,
        hidden_dim: int = 256,
        lr: float = 1e-4,
        gamma: float = 0.99,
        epsilon: float = 0.9,
        epsilon_decrement: float = 2e-4,
        epsilon_max: float = 0.9,
        epsilon_min: float = 0.05,
        batch_size: int = 64,
        memory_size: int = 10000,
        replace_target_iter: int = 200,
        tau: float = 0.005,
        deterministic: bool = False,
        device: Optional[str] = None,
    ) -> None:
        self.scenario = scenario
        self.node_order = list(node_order)
        self.num_actions = len(self.node_order)
        self.deterministic = bool(deterministic)

        # D3QN hyper-parameters
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_decrement = float(epsilon_decrement)
        self.epsilon_max = float(epsilon_max)
        self.epsilon_min = float(epsilon_min)
        self.batch_size = int(batch_size)
        self.memory_size = int(memory_size)
        self.replace_target_iter = int(replace_target_iter)
        self.tau = float(tau)
        self.learn_step_counter = 0

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if task_embedding_dim is None:
            task_embedding_dim = int(GlobalParameter.get_gat_embedding_dim())
        self.task_embedding_dim = int(task_embedding_dim)
        self.node_feat_dim = 4  # free_cpu_ratio, cpu_util_ratio, projected_share, log_active_tasks

        # State: task_embedding + node_features (all nodes concatenated)
        self.state_dim = self.task_embedding_dim + self.num_actions * self.node_feat_dim

        self.eval_net = DuelingD3QNOffloadNet(
            state_dim=self.state_dim,
            num_actions=self.num_actions,
            hidden_dim=int(hidden_dim),
        ).to(self.device)
        self.target_net = DuelingD3QNOffloadNet(
            state_dim=self.state_dim,
            num_actions=self.num_actions,
            hidden_dim=int(hidden_dim),
        ).to(self.device)
        self.target_net.load_state_dict(self.eval_net.state_dict())

        self.optimizer = optim.Adam(self.eval_net.parameters(), lr=float(lr))
        # Huber loss (Smooth L1) for robust gradients
        self.criterion = nn.SmoothL1Loss()

        # Prioritized replay buffer
        self._replay = PrioritizedReplayBuffer(maxlen=self.memory_size)

        # Episode-level tracking
        self._episode_transitions: List[Tuple[np.ndarray, int, float, List[int]]] = []
        self._pending_rewards: Dict[str, Tuple[np.ndarray, int, List[int]]] = {}

    def reset_episode(self) -> None:
        """Reset episode-level state."""
        self._episode_transitions = []
        self._pending_rewards = {}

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

    def _build_state(self, task) -> np.ndarray:
        """Build state vector: [task_embedding | node_features_flat]."""
        task_emb = self._task_embedding(task)
        node_feats = self._node_features().reshape(-1)
        return np.concatenate([task_emb, node_feats]).astype(np.float32)

    def _make_action_mask(self, candidates: Sequence[str]) -> np.ndarray:
        candidate_set = set(str(x) for x in candidates)
        return np.asarray([1 if name in candidate_set else 0 for name in self.node_order], dtype=np.int8)

    def _mask_q_values(self, q_values: np.ndarray, action_mask: np.ndarray) -> np.ndarray:
        """Mask invalid actions by setting their Q-values to -inf."""
        masked = q_values.copy()
        masked[action_mask == 0] = -1e9
        return masked

    @torch.no_grad()
    def select_action(self, task, candidates: Sequence[str]):
        """Select an action for a single task.

        Returns: (action, state, logp, value, mask)
        - action: int, selected node index
        - state: np.ndarray, state vector
        - logp: float (placeholder 0.0 for D3QN compatibility)
        - value: float (placeholder 0.0 for D3QN compatibility)
        - mask: List[int], action mask
        """
        state = self._build_state(task)
        action_mask = self._make_action_mask(candidates)

        if self.deterministic or random.random() >= self.epsilon:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.eval_net(state_tensor).squeeze(0).cpu().numpy()
            q_masked = self._mask_q_values(q_values, action_mask)
            action = int(np.argmax(q_masked))
        else:
            valid_indices = [i for i, m in enumerate(action_mask) if m == 1]
            if valid_indices:
                action = random.choice(valid_indices)
            else:
                action = int(np.argmax(action_mask))

        return action, state, 0.0, 0.0, action_mask.tolist()

    @torch.no_grad()
    def select_actions(self, tasks: Sequence, candidates_list: Sequence[Sequence[str]]):
        """Select actions for multiple tasks.

        Returns: List of (action, state, logp, value, mask) tuples.
        """
        results = []
        for task, candidates in zip(tasks, candidates_list):
            results.append(self.select_action(task, candidates))
        return results

    def store_transition(
        self,
        *,
        obs,
        action: int,
        logp: float,
        value: float,
        reward: float,
        mask: List[int],
    ) -> None:
        """Store a transition for later replay.

        The `obs` can be either a dict (from PPO-style) or an np.ndarray.
        We extract the state vector from it.
        """
        if isinstance(obs, dict):
            # PPO-style obs dict: reconstruct state vector
            task_embs = np.asarray(obs.get("task_embs", np.zeros((1, self.task_embedding_dim))), dtype=np.float32)
            node_feats = np.asarray(obs.get("node_feats", np.zeros((self.num_actions, self.node_feat_dim))), dtype=np.float32)
            task_index = int(obs.get("task_index", 0))
            if task_embs.ndim == 2 and task_index < task_embs.shape[0]:
                task_emb = task_embs[task_index]
            else:
                task_emb = task_embs.reshape(-1)[:self.task_embedding_dim]
            state = np.concatenate([task_emb, node_feats.reshape(-1)]).astype(np.float32)
        elif isinstance(obs, np.ndarray):
            state = obs
        else:
            state = np.asarray(obs, dtype=np.float32)

        self._episode_transitions.append((state, int(action), float(reward), list(mask)))

    def finish_episode(self, terminal_reward: float = 0.0) -> None:
        """Flush episode transitions into replay buffer.

        Correct successor assignment:
        - For each transition except the last, next_state is the following transition's state and done=False.
        - For the final transition, apply terminal_reward and mark done=True.
        """
        if not self._episode_transitions:
            return
        N = len(self._episode_transitions)
        for i, (state, action, reward, mask) in enumerate(self._episode_transitions):
            is_last = (i == N - 1)
            next_state = (
                self._episode_transitions[i + 1][0] if not is_last
                else self._episode_transitions[-1][0]
            )
            total_r = reward + (float(terminal_reward) if is_last else 0.0)
            self._replay.append(
                OffloadTransition(
                    state=state,
                    action=action,
                    reward=float(total_r),
                    next_state=next_state,
                    done=is_last,
                )
            )
        self._episode_transitions = []

    def update(self) -> Dict[str, float]:
        """Perform D3QN update from replay buffer.

        Returns: dict with loss metric, or empty dict if not enough samples.
        """
        if len(self._replay) < self.batch_size:
            return {}

        batch, per_indices, per_weights = self._replay.sample(self.batch_size)

        states = torch.tensor(
            np.stack([b.state for b in batch], axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.tensor(
            np.array([b.action for b in batch], dtype=np.int64),
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(1)
        rewards = torch.tensor(
            np.array([b.reward for b in batch], dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        next_states = torch.tensor(
            np.stack([b.next_state for b in batch], axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        dones = torch.tensor(
            np.array([b.done for b in batch], dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )

        # Current Q values
        q_eval = self.eval_net(states).gather(1, actions).squeeze(1)  # (B,)

        # Double DQN: use eval_net to select best next action, target_net to evaluate
        with torch.no_grad():
            q_eval_next = self.eval_net(next_states)  # (B, num_actions)
            best_next_actions = q_eval_next.argmax(dim=1, keepdim=True)  # (B, 1)
            q_next = self.target_net(next_states).gather(1, best_next_actions).squeeze(1)  # (B,)
            q_target = rewards + (1.0 - dones) * self.gamma * q_next

        # PER weights
        per_weights_t = torch.tensor(per_weights, dtype=torch.float32, device=self.device)

        # TD errors for priority update (detach)
        td_errors = (q_eval - q_target).detach().cpu().numpy()
        try:
            self._replay.update_priorities(per_indices, td_errors)
        except Exception:
            pass

        # Weighted Smooth L1 loss
        loss_tensor = torch.nn.functional.smooth_l1_loss(q_eval, q_target, reduction='none')
        loss = (per_weights_t * loss_tensor).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.eval_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        # Epsilon decay (decay towards epsilon_min)
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon - self.epsilon_decrement, self.epsilon_min)

        # Soft update target network (Polyak averaging)
        self.learn_step_counter += 1
        for tp, ep in zip(self.target_net.parameters(), self.eval_net.parameters()):
            tp.data.copy_(self.tau * ep.data + (1.0 - self.tau) * tp.data)

        return {"loss": float(loss.item()), "epsilon": float(self.epsilon)}

    def save(self, file_path: str) -> None:
        """Save model checkpoint."""
        payload = {
            "eval_net": self.eval_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": {
                "node_order": list(self.node_order),
                "state_dim": self.state_dim,
                "num_actions": self.num_actions,
                "task_embedding_dim": self.task_embedding_dim,
                "hidden_dim": self.eval_net.fc3.out_features * 2,
                "epsilon": float(self.epsilon),
                "learn_step_counter": int(self.learn_step_counter),
            },
        }
        torch.save(payload, file_path)

    def load(self, file_path: str) -> None:
        """Load model checkpoint."""
        payload = torch.load(file_path, map_location=self.device, weights_only=False)
        self.eval_net.load_state_dict(payload["eval_net"])
        self.target_net.load_state_dict(payload["target_net"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if "config" in payload:
            self.epsilon = float(payload["config"].get("epsilon", self.epsilon))
            self.learn_step_counter = int(payload["config"].get("learn_step_counter", 0))
