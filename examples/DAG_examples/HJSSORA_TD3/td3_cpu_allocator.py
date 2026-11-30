from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.GlobalParameter import GlobalParameter


class _ReplayBuffer:
    def __init__(self, *, state_dim: int, action_dim: int, capacity: int) -> None:
        self.capacity = max(1, int(capacity))
        self.state = np.zeros((self.capacity, int(state_dim)), dtype=np.float32)
        self.action = np.zeros((self.capacity, int(action_dim)), dtype=np.float32)
        self.reward = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_state = np.zeros((self.capacity, int(state_dim)), dtype=np.float32)
        self.done = np.zeros((self.capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: float,
    ) -> None:
        idx = int(self.ptr)
        self.state[idx] = np.asarray(state, dtype=np.float32)
        self.action[idx] = np.asarray(action, dtype=np.float32)
        self.reward[idx, 0] = float(reward)
        self.next_state[idx] = np.asarray(next_state, dtype=np.float32)
        self.done[idx, 0] = float(done)

        self.ptr = (idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, ...]:
        n = int(min(max(1, batch_size), self.size))
        indices = np.random.randint(0, self.size, size=n)
        state = torch.as_tensor(self.state[indices], dtype=torch.float32, device=device)
        action = torch.as_tensor(self.action[indices], dtype=torch.float32, device=device)
        reward = torch.as_tensor(self.reward[indices], dtype=torch.float32, device=device)
        next_state = torch.as_tensor(self.next_state[indices], dtype=torch.float32, device=device)
        done = torch.as_tensor(self.done[indices], dtype=torch.float32, device=device)
        return state, action, reward, next_state, done


class _Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(state_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(action_dim)),
            nn.Tanh(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class _TwinCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        input_dim = int(state_dim) + int(action_dim)

        self.q1 = nn.Sequential(
            nn.Linear(input_dim, int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(input_dim, int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([state, action], dim=-1)
        return self.q1(x), self.q2(x)

    def forward_q1(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, action], dim=-1)
        return self.q1(x)


@dataclass
class TD3EpisodeStats:
    reward_avg: float
    action_avg: float
    actor_loss: float
    critic_loss: float
    transition_count: int
    resolve_calls: int
    train_updates: int


class TD3CPUAllocator:
    """TD3 allocator for per-node CPU share decisions.

    The actor outputs a fixed-width vector. For a node with n tasks, the first n
    components are transformed into strictly positive shares and normalized.
    """

    GLOBAL_FEATURE_DIM = 4
    TASK_FEATURE_DIM = 3

    def __init__(
        self,
        *,
        max_tasks: int,
        lr: float,
        gamma: float,
        tau: float,
        batch_size: int,
        replay_size: int,
        policy_noise: float,
        noise_clip: float,
        policy_delay: int,
        exploration_noise: float,
        min_share: float,
        ddl_ref: float,
        energy_ref: float,
        device: Any,
        hidden_dim: int = 256,
        min_cpu_freq_hz: float = 1.0,
        reward_clip: float = 1e4,
        store_every: int = 4,
        train_every: int = 8,
        train_steps: int = 1,
    ) -> None:
        self.max_tasks = max(1, int(max_tasks))
        self.action_dim = self.max_tasks
        self.state_dim = self.GLOBAL_FEATURE_DIM + self.max_tasks * self.TASK_FEATURE_DIM

        self.gamma = float(max(0.0, min(1.0, gamma)))
        self.tau = float(max(1e-6, min(1.0, tau)))
        self.batch_size = max(1, int(batch_size))
        self.policy_noise = float(max(0.0, policy_noise))
        self.noise_clip = float(max(0.0, noise_clip))
        self.policy_delay = max(1, int(policy_delay))
        self.exploration_noise = float(max(0.0, exploration_noise))
        self.min_share = float(max(1e-6, min(0.49, min_share)))

        self.ddl_ref = float(max(1e-6, ddl_ref))
        self.energy_ref = float(max(1e-9, energy_ref))
        self.min_cpu_freq_hz = float(max(1e-6, min_cpu_freq_hz))
        self.reward_clip = float(max(1.0, reward_clip))
        self.store_every = max(1, int(store_every))
        self.train_every = max(1, int(train_every))
        self.train_steps = max(1, int(train_steps))

        self.device = device if isinstance(device, torch.device) else torch.device(device)

        self.actor = _Actor(self.state_dim, self.action_dim, hidden_dim).to(self.device)
        self.actor_target = _Actor(self.state_dim, self.action_dim, hidden_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = _TwinCritic(self.state_dim, self.action_dim, hidden_dim).to(self.device)
        self.critic_target = _TwinCritic(self.state_dim, self.action_dim, hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=float(lr))
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=float(lr))

        self.replay = _ReplayBuffer(state_dim=self.state_dim, action_dim=self.action_dim, capacity=int(replay_size))

        self.total_it = 0
        self.training_enabled = True

        self._episode_rewards: List[float] = []
        self._episode_action_means: List[float] = []
        self._episode_transition_count = 0
        self._last_actor_loss = float("nan")
        self._last_critic_loss = float("nan")
        self._episode_resolve_calls = 0
        self._episode_train_updates = 0

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return float(default)
        if not math.isfinite(number):
            return float(default)
        return float(number)

    @staticmethod
    def _task_workload_cycles(task: Any) -> float:
        task_size = TD3CPUAllocator._safe_float(getattr(task, "task_size", 0.0), default=0.0)
        cycles_per_bit = TD3CPUAllocator._safe_float(getattr(task, "cycles_per_bit", 0.0), default=0.0)
        return max(0.0, task_size * cycles_per_bit)

    @staticmethod
    def _task_sort_key(task: Any) -> str:
        return str(getattr(task, "id", id(task)))

    def begin_episode(self, *, training: bool) -> None:
        self.training_enabled = bool(training)
        self._episode_rewards = []
        self._episode_action_means = []
        self._episode_transition_count = 0
        self._episode_resolve_calls = 0
        self._episode_train_updates = 0

    def end_episode(self) -> TD3EpisodeStats:
        reward_avg = float(np.mean(self._episode_rewards)) if self._episode_rewards else float("nan")
        action_avg = float(np.mean(self._episode_action_means)) if self._episode_action_means else float("nan")
        return TD3EpisodeStats(
            reward_avg=reward_avg,
            action_avg=action_avg,
            actor_loss=float(self._last_actor_loss),
            critic_loss=float(self._last_critic_loss),
            transition_count=int(self._episode_transition_count),
            resolve_calls=int(self._episode_resolve_calls),
            train_updates=int(self._episode_train_updates),
        )

    def _build_state(self, *, node: Any, tasks: Sequence[Any], cpu_capacity: float, current_time: float) -> np.ndarray:
        state = np.zeros((self.state_dim,), dtype=np.float32)

        max_cpu = max(1e-9, self._safe_float(getattr(node, "max_cpu_freq", 0.0), default=0.0))
        cap = max(0.0, self._safe_float(cpu_capacity, default=0.0))
        task_count = int(min(len(tasks), self.max_tasks))

        state[0] = float(min(1.0, cap / max_cpu))
        state[1] = float(task_count / float(self.max_tasks))
        state[2] = float(min(32.0, math.log1p(max_cpu)))

        kappa = self._safe_float(getattr(node, "energy_coefficients", {}).get("exe", 0.0), default=0.0)
        state[3] = float(min(32.0, math.log1p(max(0.0, kappa) * 1e28)))

        ordered_tasks = sorted(tasks, key=self._task_sort_key)
        for i, task in enumerate(ordered_tasks[: self.max_tasks]):
            base = self.GLOBAL_FEATURE_DIM + i * self.TASK_FEATURE_DIM
            workload = self._task_workload_cycles(task)
            wait_time = max(0.0, self._safe_float(getattr(task, "wait_time", 0.0), default=0.0))
            task_size = max(0.0, self._safe_float(getattr(task, "task_size", 0.0), default=0.0))

            state[base + 0] = float(min(32.0, math.log1p(workload / 1e6)))
            state[base + 1] = float(min(32.0, math.log1p(task_size / 1e5)))
            state[base + 2] = float(min(32.0, math.log1p(wait_time + max(0.0, current_time))))

        return state

    def _action_to_shares(self, action: np.ndarray, task_count: int) -> np.ndarray:
        n = int(task_count)
        if n <= 0:
            return np.zeros((0,), dtype=np.float32)
        if n > self.max_tasks:
            return np.full((n,), 1.0 / float(n), dtype=np.float32)

        raw = np.asarray(action[:n], dtype=np.float32)
        weights = np.maximum(raw + 1.0, 0.0) + 1e-6
        sum_weights = float(np.sum(weights))
        if (not math.isfinite(sum_weights)) or sum_weights <= 0.0:
            shares = np.full((n,), 1.0 / float(n), dtype=np.float32)
        else:
            shares = weights / sum_weights

        floor = float(self.min_share)
        if floor * float(n) >= 1.0:
            shares = np.full((n,), 1.0 / float(n), dtype=np.float32)
        else:
            shares = shares * (1.0 - floor * float(n)) + floor
            shares = shares / np.sum(shares)

        shares = np.maximum(shares, 1e-6)
        shares = shares / np.sum(shares)
        return shares.astype(np.float32)

    def _compute_reward(self, *, node: Any, tasks: Sequence[Any], shares: np.ndarray, cpu_capacity: float) -> float:
        if not tasks:
            return 0.0

        kappa = self._safe_float(getattr(node, "energy_coefficients", {}).get("exe", 0.0), default=0.0)
        omega_1 = self._safe_float(getattr(GlobalParameter, "OMEGA_1", 1.0), default=1.0)
        omega_2 = self._safe_float(getattr(GlobalParameter, "OMEGA_2", 0.0), default=0.0)

        cap = max(0.0, self._safe_float(cpu_capacity, default=0.0))
        penalties: List[float] = []

        for task, share in zip(tasks, shares):
            workload = self._task_workload_cycles(task)
            if workload <= 0.0:
                continue
            freq = max(self.min_cpu_freq_hz, float(max(0.0, share) * cap))
            est_latency = workload / max(freq, 1e-9)
            est_energy = kappa * (freq ** 2) * workload

            latency_norm = est_latency / self.ddl_ref
            energy_norm = est_energy / self.energy_ref
            weighted = omega_1 * latency_norm + omega_2 * energy_norm
            if math.isfinite(weighted):
                penalties.append(float(weighted))

        if not penalties:
            return 0.0

        reward = -float(np.mean(penalties))
        reward = float(max(-self.reward_clip, min(self.reward_clip, reward)))
        return reward

    def _train_step(self) -> bool:
        if (not self.training_enabled) or self.replay.size < self.batch_size:
            return False

        self.total_it += 1
        state, action, reward, next_state, done = self.replay.sample(self.batch_size, self.device)

        with torch.no_grad():
            noise = torch.randn_like(action) * self.policy_noise
            noise = noise.clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-1.0, 1.0)

            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = reward + (1.0 - done) * self.gamma * torch.min(target_q1, target_q2)

        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optim.step()
        self._last_critic_loss = float(critic_loss.item())

        if self.total_it % self.policy_delay != 0:
            return True

        actor_action = self.actor(state)
        actor_loss = -self.critic.forward_q1(state, actor_action).mean()

        self.actor_optim.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optim.step()
        self._last_actor_loss = float(actor_loss.item())

        with torch.no_grad():
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.mul_(1.0 - self.tau).add_(self.tau * param.data)
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.mul_(1.0 - self.tau).add_(self.tau * param.data)
        return True

    def resolve_fractions(
        self,
        *,
        node: Any,
        tasks: Sequence[Any],
        cpu_capacity: float,
        current_time: float,
        training: bool,
    ) -> Dict[str, float]:
        if not tasks:
            return {}

        self._episode_resolve_calls += 1

        ordered_tasks = sorted(list(tasks), key=self._task_sort_key)
        task_count = len(ordered_tasks)

        state = self._build_state(node=node, tasks=ordered_tasks, cpu_capacity=float(cpu_capacity), current_time=float(current_time))

        if task_count > self.max_tasks:
            action = np.zeros((self.action_dim,), dtype=np.float32)
            shares = np.full((task_count,), 1.0 / float(task_count), dtype=np.float32)
        else:
            with torch.no_grad():
                state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                action_tensor = self.actor(state_tensor)
                action = action_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)

            if bool(training) and self.exploration_noise > 0.0:
                noise = np.random.normal(0.0, self.exploration_noise, size=self.action_dim).astype(np.float32)
                action = np.clip(action + noise, -1.0, 1.0)

            shares = self._action_to_shares(action, task_count)

        reward = self._compute_reward(
            node=node,
            tasks=ordered_tasks,
            shares=shares,
            cpu_capacity=float(cpu_capacity),
        )

        self._episode_rewards.append(float(reward))
        self._episode_action_means.append(float(np.mean(shares)) if shares.size > 0 else 0.0)

        self.training_enabled = bool(training)
        if self._episode_resolve_calls % self.store_every == 0:
            done = 1.0
            self.replay.add(state, action, reward, state, done)
            self._episode_transition_count += int(task_count)

        if self.training_enabled and (self._episode_resolve_calls % self.train_every == 0):
            for _ in range(self.train_steps):
                updated = self._train_step()
                if updated:
                    self._episode_train_updates += 1

        fractions: Dict[str, float] = {}
        for task, share in zip(ordered_tasks, shares):
            task_id = str(getattr(task, "id", id(task)))
            fractions[task_id] = float(max(1e-6, share))

        total = float(sum(fractions.values()))
        if total > 0.0:
            for task_id in list(fractions.keys()):
                fractions[task_id] = float(fractions[task_id] / total)
        else:
            equal = 1.0 / float(max(1, len(fractions)))
            for task_id in list(fractions.keys()):
                fractions[task_id] = float(equal)

        return fractions

    def save(self, path: str) -> None:
        payload = {
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_optim": self.actor_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "max_tasks": int(self.max_tasks),
            "state_dim": int(self.state_dim),
            "action_dim": int(self.action_dim),
        }
        torch.save(payload, path)

    def load(self, path: str, *, strict: bool = False) -> None:
        data = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(data.get("actor", {}), strict=strict)
        self.actor_target.load_state_dict(data.get("actor_target", {}), strict=strict)
        self.critic.load_state_dict(data.get("critic", {}), strict=strict)
        self.critic_target.load_state_dict(data.get("critic_target", {}), strict=strict)

        actor_optim_state = data.get("actor_optim")
        critic_optim_state = data.get("critic_optim")
        if isinstance(actor_optim_state, dict):
            self.actor_optim.load_state_dict(actor_optim_state)
        if isinstance(critic_optim_state, dict):
            self.critic_optim.load_state_dict(critic_optim_state)
