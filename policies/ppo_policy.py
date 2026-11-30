import random
from dataclasses import dataclass
from typing import Generator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


def _to_tensor_2d(x: Sequence[Sequence[float]], device: torch.device) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.float32, device=device)

def _to_tensor_1d(x: Sequence[float], device: torch.device) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.float32, device=device)

class PPOBuffer:
    """HPPO-style PPOBuffer (discrete actions).

    Mirrors the key ideas in HPPO.py:
    - store_dis(obs, act, rew, val, logp)
    - finish_path(last_val)
    - get(batch_size): yields mini-batches and normalizes advantages

    This buffer stores trajectories and computes GAE(λ) advantages.
    """

    def __init__(self, obs_dim: int, size: int, gamma: float, lam: float, device: torch.device):
        self.obs_buf = torch.zeros((size, obs_dim), dtype=torch.float32, device=device)
        self.act_buf = torch.zeros((size,), dtype=torch.int64, device=device)
        self.adv_buf = torch.zeros((size,), dtype=torch.float32, device=device)
        self.rew_buf = torch.zeros((size,), dtype=torch.float32, device=device)
        self.ret_buf = torch.zeros((size,), dtype=torch.float32, device=device)
        self.val_buf = torch.zeros((size,), dtype=torch.float32, device=device)
        self.logp_buf = torch.zeros((size,), dtype=torch.float32, device=device)

        self.gamma = float(gamma)
        self.lam = float(lam)
        self.ptr = 0
        self.path_start_idx = 0
        self.max_size = int(size)
        self.device = device

    def store_dis(self, obs: Sequence[float], act: int, rew: float, val: float, logp: float) -> None:
        if self.ptr >= self.max_size:
            raise RuntimeError(f"PPOBuffer overflow: ptr={self.ptr} max_size={self.max_size}")
        self.obs_buf[self.ptr] = _to_tensor_1d(obs, self.device)
        self.act_buf[self.ptr] = int(act)
        self.rew_buf[self.ptr] = float(rew)
        self.val_buf[self.ptr] = float(val)
        self.logp_buf[self.ptr] = float(logp)
        self.ptr += 1

    def finish_path(self, last_val: float = 0.0) -> None:
        """Compute GAE advantages and returns for the trajectory since path_start_idx."""
        path_slice = slice(self.path_start_idx, self.ptr)
        if self.ptr == self.path_start_idx:
            return

        rews = torch.cat([self.rew_buf[path_slice], torch.tensor([last_val], device=self.device)])
        vals = torch.cat([self.val_buf[path_slice], torch.tensor([last_val], device=self.device)])

        # GAE-Lambda advantage
        deltas = rews[:-1] + self.gamma * vals[1:] - vals[:-1]
        adv = torch.zeros_like(deltas)
        gae = 0.0
        for i in reversed(range(deltas.shape[0])):
            gae = deltas[i] + self.gamma * self.lam * gae
            adv[i] = gae
        self.adv_buf[path_slice] = adv

        # Rewards-to-go (returns)
        ret = torch.zeros_like(rews[:-1])
        running = last_val
        for i in reversed(range(rews.shape[0] - 1)):
            running = rews[i] + self.gamma * running
            ret[i] = running
        self.ret_buf[path_slice] = ret

        self.path_start_idx = self.ptr

    def get(self, batch_size: int) -> Generator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None, None]:
        """Yield mini-batches: (obs, act, adv, ret, logp)."""
        if self.ptr == 0:
            return

        obs = self.obs_buf[: self.ptr]
        act = self.act_buf[: self.ptr]
        adv = self.adv_buf[: self.ptr]
        ret = self.ret_buf[: self.ptr]
        logp = self.logp_buf[: self.ptr]

        # IMPORTANT: do not normalize obs here unless you also used the exact same
        # preprocessing when computing/storing old log-probs. Otherwise PPO's
        # ratio/KL will be inconsistent.
        adv = (adv - adv.mean()) / (adv.std(unbiased=False).clamp_min(1e-6))

        indices = torch.randperm(self.ptr, device=self.device)
        for start in range(0, self.ptr, batch_size):
            mb_idx = indices[start : start + batch_size]
            if mb_idx.numel() < batch_size:
                break
            yield obs[mb_idx], act[mb_idx], adv[mb_idx], ret[mb_idx], logp[mb_idx]

    def clear(self) -> None:
        self.ptr = 0
        self.path_start_idx = 0


class DiscreteActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_size: int = 256):
        super().__init__()

        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, act_dim),
        )

        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def policy_dist(self, obs: torch.Tensor) -> Categorical:
        logits = self.actor(obs)
        return Categorical(logits=logits)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


class PPOPolicy:
    """Discrete PPO policy for RayCloudSim.

    This follows the same usage style as `policies.dqrl_policy.DQRLPolicy`:
    - `action, state = policy.act(env, task)`
    - `policy.store_transition(state, action, reward, next_state, done)`
    - `policy.update()` periodically

    Notes:
        - Action is a *contiguous* index (0..num_actions-1) mapped to a scenario node.
            Some scenarios use non-contiguous NodeId values, so you must not index
            `env.scenario.node_id2name` directly with the action.
    - Observation mirrors DQRLPolicy: [free_cpu_freq for nodes] + [free_bandwidth for links]
    """

    def __init__(
        self,
        env,
        lr: float = 5e-5,
        hidden_size: int = 256,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        buffer_size: int = 4096,
        clip_ratio: float = 0.1,
        train_epochs: int = 10,
        minibatch_size: int = 64,
        target_kl: float = 0.01,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        deterministic: bool = False,
        device: Optional[str] = None,
    ):
        self.env = env

        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.buffer_size = int(buffer_size)
        self.clip_ratio = float(clip_ratio)
        self.train_epochs = int(train_epochs)
        self.minibatch_size = int(minibatch_size)
        self.target_kl = float(target_kl)
        self.vf_coef = float(vf_coef)
        self.ent_coef = float(ent_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.deterministic = bool(deterministic)

        # Build a stable action mapping: action_index -> node_name.
        # In RayCloudSim, WirelessNode (flag_only_wireless=True) is typically an end device,
        # not an offloading destination, so we filter actions to wired (non-wireless) nodes.
        wired_node_names: Optional[Sequence[str]] = None
        if hasattr(env.scenario, "get_wired_nodes"):
            wn = env.scenario.get_wired_nodes()
            if isinstance(wn, dict):
                wired_node_names = list(wn.keys())
            else:
                wired_node_names = list(wn)

        node_id2name = getattr(env.scenario, "node_id2name", {})
        if isinstance(node_id2name, dict) and len(node_id2name) > 0:
            node_ids = sorted(node_id2name.keys())
            candidate_names = [node_id2name[i] for i in node_ids]
        else:
            # Fallback: use scenario node names directly.
            candidate_names = list(env.scenario.get_nodes())

        if wired_node_names is not None and len(wired_node_names) > 0:
            wired_set = set(wired_node_names)
            filtered = [n for n in candidate_names if n in wired_set]
            # Safety fallback: never end up with an empty action space.
            self._action_index2node_name = filtered if len(filtered) > 0 else candidate_names
        else:
            self._action_index2node_name = candidate_names
        self.num_actions = len(self._action_index2node_name)

        obs0 = self._make_observation(env, task=None)
        self.obs_dim = len(obs0)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = DiscreteActorCritic(self.obs_dim, self.num_actions, hidden_size=hidden_size).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        self.buffer = PPOBuffer(
            obs_dim=self.obs_dim,
            size=self.buffer_size,
            gamma=self.gamma,
            lam=self.gae_lambda,
            device=self.device,
        )

    def action_to_node_name(self, action: int) -> str:
        return self._action_index2node_name[int(action)]

    def _task_features(self, task) -> List[float]:
        if task is None:
            return [0.0, 0.0, 0.0]
        task_size = float(getattr(task, "task_size", 0.0))
        cycles_per_bit = float(getattr(task, "cycles_per_bit", 0.0))
        trans_bit_rate = float(getattr(task, "trans_bit_rate", 0.0))
        # Log-scale to reduce magnitude differences.
        return [
            float(torch.log1p(torch.tensor(task_size)).item()),
            float(torch.log1p(torch.tensor(cycles_per_bit)).item()),
            float(torch.log1p(torch.tensor(trans_bit_rate)).item()),
        ]

    def _make_observation(self, env, task) -> List[float]:
        buffer_obs = [
            env.scenario.get_node(node_name).task_buffer.free_size
            for node_name in env.scenario.get_wired_nodes()]
        cpu_obs = [
            env.scenario.get_node(node_name).free_cpu_freq
            for node_name in env.scenario.get_wired_nodes()
        ]
        bw_obs = [
            env.scenario.get_link(link_name[0], link_name[1]).free_bandwidth
            for link_name in env.scenario.get_links()
        ]
        return cpu_obs + buffer_obs + bw_obs + self._task_features(task)

    @torch.no_grad()
    def act(self, env, task) -> Tuple[int, List[float]]:
        # Backward compatible:
        # - act(env, single_task) -> (action, obs)
        # - act(env, [task1, task2, ...]) -> (actions, obses)
        if isinstance(task, (list, tuple)):
            return self.act_batch(env, task)

        obs = self._make_observation(env, task)
        obs_tensor = _to_tensor_2d([obs], self.device)
        dist = self.model.policy_dist(obs_tensor)

        if self.deterministic:
            action = torch.argmax(dist.probs, dim=-1).item()
        else:
            action = dist.sample().item()

        return action, obs

    @torch.no_grad()
    def act_batch(self, env, tasks: Sequence) -> Tuple[List[int], List[List[float]]]:
        """One-shot decision for all tasks arriving in the current time slot.

        Returns:
            actions: list of node indices, one per task
            obses: list of observations, one per task
        """
        obses = [self._make_observation(env, t) for t in tasks]
        if len(obses) == 0:
            return [], []

        obs_tensor = _to_tensor_2d(obses, self.device)
        dist = self.model.policy_dist(obs_tensor)

        if self.deterministic:
            actions = torch.argmax(dist.probs, dim=-1)
        else:
            actions = dist.sample()

        return actions.tolist(), obses

    @torch.no_grad()
    def act_logp_val(self, env, obs: List[float], act: int) -> Tuple[float, float]:
        """Return (logp, value) under CURRENT policy for the given (obs, act).
        Used at action-time to store old_logp/old_val correctly.
        """
        obs_tensor = _to_tensor_2d([obs], self.device)
        dist = self.model.policy_dist(obs_tensor)
        act_tensor = torch.tensor([act], dtype=torch.int64, device=self.device)
        logp = dist.log_prob(act_tensor).item()
        val = self.model.value(obs_tensor).item()
        return float(logp), float(val)
    
    @torch.no_grad()
    def act_with_info(self, env, task):
        obs = self._make_observation(env, task)
        obs_tensor = _to_tensor_2d([obs], self.device)
        dist = self.model.policy_dist(obs_tensor)
        value = self.model.value(obs_tensor).item()

        if self.deterministic:
            action = torch.argmax(dist.probs, dim=-1).item()
        else:
            action = dist.sample().item()

        logp = dist.log_prob(torch.tensor([action], device=self.device)).item()
        return action, obs, logp, value

    def store_transition_with_old(
            self,
            state: List[float],
            action: int,
            reward: float,
            old_logp: float,
            old_val: float,
    ) -> None:
        """Store transition using logp/val computed at action-time (true old policy)."""
        self.buffer.store_dis(state, int(action), float(reward), float(old_val), float(old_logp))
        # 每个 task 是 1-step episode
        self.buffer.finish_path(last_val=0.0)

    def _evaluate_action(self, obs: List[float], act: int) -> Tuple[float, float, float]:
        """Returns (logp, value, entropy) under current policy."""
        obs_tensor = _to_tensor_2d([obs], self.device)
        dist = self.model.policy_dist(obs_tensor)
        act_tensor = torch.tensor([act], dtype=torch.int64, device=self.device)

        logp = dist.log_prob(act_tensor).item()
        entropy = dist.entropy().item()
        val = self.model.value(obs_tensor).item()
        return logp, val, entropy

    @torch.no_grad()
    def _value_of_obs(self, obs: Optional[List[float]]) -> float:
        if obs is None:
            return 0.0
        obs_tensor = _to_tensor_2d([obs], self.device)
        return self.model.value(obs_tensor).item()

    def store_transition(
        self,
        state,
        action,
        reward: float,
        next_state,
        done: bool,
    ) -> None:
        # Batch mode: store a group transition with a single global reward.
        if isinstance(action, (list, tuple)):
            self._store_transition_batch(
                states=state,
                actions=action,
                global_reward=reward,
                next_states=next_state,
                done=done,
                normalize_by_group_size=True,
            )
            return

        # Compute logp/value with current params. In this repo's loop, params
        # don't change between `act` and `store_transition` (until `update()` runs).
        logp, val, _ = self._evaluate_action(state, action)

        # Finish trajectory when done (RayCloudSim demo10 treats each task as an episode).
        # If you ever switch to multi-step trajectories, call finish_path only at episode end.
        """if done:
            self.buffer.finish_path(last_val=0.0)
        else:
            self.buffer.finish_path(last_val=self._value_of_obs(next_state))"""

        self.buffer.store_dis(state, action, reward, val, logp)
        self.buffer.finish_path(last_val=0.0)

    def _store_transition_batch(
        self,
        states: Sequence[List[float]],
        actions: Sequence[int],
        global_reward: float,
        next_states: Optional[Sequence[Optional[List[float]]]],
        done: bool,
        normalize_by_group_size: bool = True,
    ) -> None:
        if len(states) != len(actions):
            raise ValueError(f"states/actions length mismatch: {len(states)} vs {len(actions)}")
        if len(states) == 0:
            return
        if not done:
            raise NotImplementedError(
                "Batch (time-slot) transitions are expected to be one-step with done=True. "
                "If you need multi-step group trajectories, we can extend this safely."
            )

        reward_per = float(global_reward)
        if normalize_by_group_size:
            reward_per = float(global_reward) / float(len(states))

        # Vectorized logp/value under current policy.
        obs_tensor = _to_tensor_2d(states, self.device)
        dist = self.model.policy_dist(obs_tensor)
        act_tensor = torch.tensor(list(actions), dtype=torch.int64, device=self.device)
        logp_tensor = dist.log_prob(act_tensor)
        val_tensor = self.model.value(obs_tensor)

        # Each task-decision is treated as an independent 1-step episode.
        for i in range(len(states)):
            self.buffer.store_dis(
                states[i],
                int(actions[i]),
                reward_per,
                float(val_tensor[i].item()),
                float(logp_tensor[i].item()),
            )
            self.buffer.finish_path(last_val=0.0)

    def update(self) -> float:
        if self.buffer.ptr == 0:
            return 0.0

        total_loss_value = 0.0
        total_updates = 0

        effective_minibatch = min(self.minibatch_size, self.buffer.ptr)
        for _ in range(self.train_epochs):
            for mb_obs, mb_act, mb_adv, mb_ret, mb_old_logp in self.buffer.get(effective_minibatch):
                dist = self.model.policy_dist(mb_obs)
                new_logp = dist.log_prob(mb_act)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - mb_old_logp)
                clipped_ratio = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio)
                policy_loss = -(torch.min(ratio * mb_adv, clipped_ratio * mb_adv)).mean()

                value = self.model.value(mb_obs)
                value_loss = 0.5 * (mb_ret - value).pow(2).mean()

                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

                approx_kl = (mb_old_logp - new_logp).mean().item()
                if self.target_kl > 0 and approx_kl > 1.5 * self.target_kl:
                    break

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.max_grad_norm > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_loss_value += loss.item()
                total_updates += 1

        self.buffer.clear()
        if total_updates == 0:
            return float("nan")
        return total_loss_value / total_updates

    def save(self, path: str) -> None:
        torch.save({"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict()}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
