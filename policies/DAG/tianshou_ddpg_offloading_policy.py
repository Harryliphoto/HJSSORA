"""Tianshou DDPG-based offloading policy for RayCloudSim.

DDPG is a continuous-control algorithm, while task offloading is a discrete
node-selection problem. This wrapper lets the DDPG actor output one continuous
preference score per candidate node, then applies the service-availability mask
and picks the valid node with the largest score.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from tianshou.data import Batch, ReplayBuffer

from core.GlobalParameter import GlobalParameter

try:
    from gymnasium import spaces
except ImportError:  # pragma: no cover - compatibility with older Tianshou envs.
    from gym import spaces  # type: ignore

try:
    from tianshou.algorithm.algorithm_base import policy_within_training_step
    from tianshou.algorithm.modelfree.ddpg import ContinuousDeterministicPolicy, DDPG
    from tianshou.algorithm.optim import AdamOptimizerFactory

    _TIANSHOU_API = "v2"
except ModuleNotFoundError:
    try:
        from tianshou.policy import DDPGPolicy
    except ModuleNotFoundError as exc:  # pragma: no cover - import-time diagnostics.
        raise ModuleNotFoundError(
            "Tianshou is installed, but neither the new tianshou.algorithm API nor "
            "the legacy tianshou.policy.DDPGPolicy API is available. Please install "
            "a Tianshou version that provides DDPG."
        ) from exc

    ContinuousDeterministicPolicy = None  # type: ignore
    DDPG = None  # type: ignore
    AdamOptimizerFactory = None  # type: ignore
    policy_within_training_step = None  # type: ignore
    _TIANSHOU_API = "legacy"


@dataclass
class _DDPGOffloadTransition:
    state: np.ndarray
    action_vector: np.ndarray
    reward: float
    next_state: np.ndarray
    done: bool


class _DDPGActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.max_action = 1.0
        self.net = nn.Sequential(
            nn.Linear(int(state_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim) // 2),
            nn.ReLU(),
            nn.Linear(int(hidden_dim) // 2, int(action_dim)),
            nn.Tanh(),
        )

    def forward(self, obs, state=None, info=None):
        del info
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=next(self.parameters()).device)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        return self.net(obs_t), state


class _DDPGCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(state_dim) + int(action_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, obs, act=None, info=None):
        del info
        device = next(self.parameters()).device
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        if act is None:
            act_t = torch.zeros((obs_t.shape[0], 0), dtype=torch.float32, device=device)
        else:
            act_t = torch.as_tensor(act, dtype=torch.float32, device=device)
            if act_t.ndim == 1:
                act_t = act_t.unsqueeze(0)
        x = torch.cat([obs_t.flatten(1), act_t.flatten(1)], dim=1)
        return self.net(x).squeeze(-1)


class TianshouDDPGOffloadingPolicy:
    """Per-agent Tianshou DDPG wrapper compatible with the HJSSORA loop."""

    def __init__(
        self,
        *,
        scenario,
        node_order: Sequence[str],
        task_embedding_dim: Optional[int] = None,
        hidden_dim: int = 256,
        actor_lr: float = 1e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,
        exploration_noise: float = 0.1,
        batch_size: int = 64,
        memory_size: int = 10000,
        min_update_size: Optional[int] = None,
        reward_clip: Optional[Tuple[float, float]] = (-20.0, 0.0),
        deterministic: bool = False,
        device: Optional[str] = None,
    ) -> None:
        self.scenario = scenario
        self.node_order = list(node_order)
        self.num_actions = len(self.node_order)
        self.deterministic = bool(deterministic)
        self.exploration_noise = float(exploration_noise)
        self.batch_size = int(batch_size)
        self.memory_size = int(memory_size)
        self.min_update_size = int(min_update_size) if min_update_size is not None else int(batch_size)
        self.reward_clip = reward_clip
        self.gamma = float(gamma)
        self.tau = float(tau)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if task_embedding_dim is None:
            task_embedding_dim = int(GlobalParameter.get_gat_embedding_dim())
        self.task_embedding_dim = int(task_embedding_dim)
        self.node_feat_dim = 4
        self.state_dim = self.task_embedding_dim + self.num_actions * self.node_feat_dim

        self.actor = _DDPGActor(self.state_dim, self.num_actions, int(hidden_dim)).to(self.device)
        self.critic = _DDPGCritic(self.state_dim, self.num_actions, int(hidden_dim)).to(self.device)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.state_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.num_actions,),
            dtype=np.float32,
        )

        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=float(actor_lr))
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=float(critic_lr))

        if _TIANSHOU_API == "v2":
            self.policy = ContinuousDeterministicPolicy(
                actor=self.actor,
                exploration_noise=None,
                action_space=self.action_space,
                observation_space=self.observation_space,
                action_scaling=False,
                action_bound_method=None,
            )
            self.algorithm = DDPG(
                policy=self.policy,
                policy_optim=AdamOptimizerFactory(lr=float(actor_lr)),
                critic=self.critic,
                critic_optim=AdamOptimizerFactory(lr=float(critic_lr)),
                tau=float(tau),
                gamma=float(gamma),
                n_step_return_horizon=1,
            )
            try:
                self.algorithm.to(self.device)
            except Exception:
                pass
        else:
            self.policy = _build_legacy_ddpg_policy(
                actor=self.actor,
                actor_optim=self.actor_optim,
                critic=self.critic,
                critic_optim=self.critic_optim,
                action_space=self.action_space,
                tau=float(tau),
                gamma=float(gamma),
            )
            self.algorithm = None
            try:
                self.policy.to(self.device)
            except Exception:
                pass

        self.buffer = ReplayBuffer(size=self.memory_size)
        self._episode_transitions: List[_DDPGOffloadTransition] = []
        self.learn_step_counter = 0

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
            feats.append([free_cpu_ratio, cpu_util_ratio, projected_share_if_assigned, log_active_tasks])
        return np.asarray(feats, dtype=np.float32)

    def _build_state(self, task) -> np.ndarray:
        task_emb = self._task_embedding(task)
        node_feats = self._node_features().reshape(-1)
        return np.concatenate([task_emb, node_feats]).astype(np.float32)

    def _build_states(self, tasks: Sequence) -> np.ndarray:
        node_feats = self._node_features().reshape(-1)
        states = [
            np.concatenate([self._task_embedding(task), node_feats]).astype(np.float32)
            for task in tasks
        ]
        if not states:
            return np.zeros((0, self.state_dim), dtype=np.float32)
        return np.stack(states, axis=0).astype(np.float32)

    def _make_action_mask(self, candidates: Sequence[str]) -> np.ndarray:
        candidate_set = set(str(x) for x in candidates)
        return np.asarray([1 if name in candidate_set else 0 for name in self.node_order], dtype=np.int8)

    def _select_from_scores(self, scores: np.ndarray, action_mask: np.ndarray) -> int:
        valid_indices = np.flatnonzero(action_mask.astype(bool))
        if valid_indices.size == 0:
            return int(np.argmax(scores))
        masked = np.asarray(scores, dtype=np.float32).copy()
        masked[action_mask == 0] = -np.inf
        return int(np.argmax(masked))

    @torch.no_grad()
    def select_action(self, task, candidates: Sequence[str]):
        return self.select_actions([task], [candidates])[0]

    @torch.no_grad()
    def select_actions(self, tasks: Sequence, candidates_list: Sequence[Sequence[str]]):
        if not tasks:
            return []

        states = self._build_states(tasks)
        action_masks = np.stack(
            [self._make_action_mask(candidates) for candidates in candidates_list],
            axis=0,
        ).astype(np.int8)

        batch = Batch(
            obs=states,
            info=np.asarray([{} for _ in range(len(tasks))], dtype=object),
        )
        action_scores = _to_numpy(self.policy(batch).act).astype(np.float32, copy=False)
        action_scores = action_scores.reshape(len(tasks), self.num_actions)

        if (not self.deterministic) and self.exploration_noise > 0.0:
            action_scores = action_scores + np.random.normal(
                loc=0.0,
                scale=float(self.exploration_noise),
                size=action_scores.shape,
            ).astype(np.float32)
            action_scores = np.clip(action_scores, -1.0, 1.0)

        results = []
        for idx in range(len(tasks)):
            scores = action_scores[idx]
            mask = action_masks[idx]
            action = self._select_from_scores(scores, mask)
            obs = {
                "state": states[idx],
                "action_vector": scores.astype(np.float32),
                "action_mask": mask.astype(np.int8),
            }
            results.append((int(action), obs, 0.0, 0.0, mask.tolist()))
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
        del action, logp, value, mask
        if isinstance(obs, dict):
            state = np.asarray(obs.get("state"), dtype=np.float32).reshape(-1)
            action_vector = np.asarray(obs.get("action_vector"), dtype=np.float32).reshape(-1)
        else:
            state = np.asarray(obs, dtype=np.float32).reshape(-1)
            action_vector = np.zeros((self.num_actions,), dtype=np.float32)

        if state.shape[0] != self.state_dim:
            fixed = np.zeros((self.state_dim,), dtype=np.float32)
            fixed[: min(self.state_dim, state.shape[0])] = state[: self.state_dim]
            state = fixed
        if action_vector.shape[0] != self.num_actions:
            fixed_action = np.zeros((self.num_actions,), dtype=np.float32)
            fixed_action[: min(self.num_actions, action_vector.shape[0])] = action_vector[: self.num_actions]
            action_vector = fixed_action

        reward_value = float(reward)
        if self.reward_clip is not None:
            low, high = self.reward_clip
            reward_value = float(np.clip(reward_value, low, high))

        self._episode_transitions.append(
            _DDPGOffloadTransition(
                state=state.astype(np.float32),
                action_vector=np.clip(action_vector, -1.0, 1.0).astype(np.float32),
                reward=reward_value,
                next_state=state.astype(np.float32),
                done=False,
            )
        )

    def finish_episode(self, terminal_reward: float = 0.0) -> None:
        if not self._episode_transitions:
            return
        n = len(self._episode_transitions)
        for idx, transition in enumerate(self._episode_transitions):
            is_last = idx == n - 1
            next_state = self._episode_transitions[idx + 1].state if not is_last else transition.state
            reward = transition.reward + (float(terminal_reward) if is_last else 0.0)
            if self.reward_clip is not None:
                low, high = self.reward_clip
                reward = float(np.clip(reward, low, high))

            batch = Batch(
                obs=transition.state.astype(np.float32),
                act=transition.action_vector.astype(np.float32),
                rew=np.float32(reward),
                terminated=bool(is_last),
                truncated=False,
                done=bool(is_last),
                obs_next=next_state.astype(np.float32),
                info={},
                policy=Batch(),
            )
            self.buffer.add(batch)
        self._episode_transitions = []

    def update(self) -> Dict[str, float]:
        if len(self.buffer) < self.min_update_size:
            return {}
        sample_size = min(len(self.buffer), max(1, int(self.batch_size)))
        if _TIANSHOU_API == "v2":
            with policy_within_training_step(self.policy):
                stats = self.algorithm.update(self.buffer, sample_size=sample_size)
        else:
            stats = _legacy_policy_update(self.policy, self.buffer, sample_size)
        self.learn_step_counter += 1
        return _normalize_update_stats(stats)

    def get_state_dict(self) -> Dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "config": {
                "node_order": list(self.node_order),
                "state_dim": int(self.state_dim),
                "num_actions": int(self.num_actions),
                "task_embedding_dim": int(self.task_embedding_dim),
                "gamma": float(self.gamma),
                "tau": float(self.tau),
                "learn_step_counter": int(self.learn_step_counter),
            },
        }

    def save(self, file_path: str) -> None:
        torch.save(self.get_state_dict(), file_path)

    def load(self, file_path: str) -> None:
        payload = torch.load(file_path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])
        if "config" in payload:
            self.learn_step_counter = int(payload["config"].get("learn_step_counter", 0))


def _normalize_update_stats(stats) -> Dict[str, float]:
    if stats is None:
        return {}
    if hasattr(stats, "__dataclass_fields__"):
        data = asdict(stats)
    elif isinstance(stats, dict):
        data = dict(stats)
    else:
        data = {
            key: getattr(stats, key)
            for key in dir(stats)
            if not key.startswith("_") and isinstance(getattr(stats, key), (int, float, np.number))
        }
    normalized: Dict[str, float] = {}
    for key, value in data.items():
        try:
            normalized[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return normalized


def _to_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, Batch):
        if hasattr(value, "act"):
            return _to_numpy(value.act)
        return np.asarray(value)
    if isinstance(value, (tuple, list)) and value:
        return _to_numpy(value[0])
    return np.asarray(value)


def _build_legacy_ddpg_policy(
    *,
    actor: nn.Module,
    actor_optim: torch.optim.Optimizer,
    critic: nn.Module,
    critic_optim: torch.optim.Optimizer,
    action_space,
    tau: float,
    gamma: float,
):
    """Create DDPGPolicy across common Tianshou 0.x constructor variants."""
    common_kwargs = {
        "actor": actor,
        "actor_optim": actor_optim,
        "critic": critic,
        "critic_optim": critic_optim,
        "tau": float(tau),
        "gamma": float(gamma),
        "exploration_noise": None,
        "estimation_step": 1,
    }
    for kwargs in (
        {
            **common_kwargs,
            "action_space": action_space,
            "action_scaling": False,
            "action_bound_method": "",
        },
        {**common_kwargs, "action_space": action_space},
        common_kwargs,
    ):
        try:
            return DDPGPolicy(**kwargs)  # type: ignore[name-defined]
        except (TypeError, AssertionError):
            continue

    try:
        return DDPGPolicy(  # type: ignore[name-defined]
            actor,
            actor_optim,
            critic,
            critic_optim,
            tau=float(tau),
            gamma=float(gamma),
            exploration_noise=None,
            estimation_step=1,
            action_space=action_space,
        )
    except (TypeError, AssertionError):
        return DDPGPolicy(  # type: ignore[name-defined]
            actor,
            actor_optim,
            critic,
            critic_optim,
            float(tau),
            float(gamma),
            None,
        )


def _legacy_policy_update(policy, buffer: ReplayBuffer, sample_size: int):
    """Run one update against common Tianshou 0.x DDPGPolicy signatures."""
    for args, kwargs in (
        ((sample_size, buffer), {}),
        ((sample_size, buffer), {"batch_size": sample_size}),
        ((0, buffer), {}),
    ):
        try:
            return policy.update(*args, **kwargs)
        except TypeError:
            continue
    return policy.update(sample_size, buffer)
