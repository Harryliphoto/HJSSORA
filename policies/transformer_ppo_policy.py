from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from core.state_encoding import StateEncodingPipeline


@dataclass
class RolloutStep:
    node_states: torch.Tensor  # [N, node_feat_dim]
    task_features: torch.Tensor  # [M, task_feat_dim]
    actions: torch.Tensor  # [M] int64 (may be empty)
    old_logprob_mean: torch.Tensor  # []
    old_value: torch.Tensor  # []
    reward: float
    done: bool


class CentralizedTransformerActorCritic(nn.Module):
    """Centralized Actor-Critic with Transformer token encoding.

    - Backbone: StateEncodingPipeline produces encoded tokens of shape [N+M, d]
    - Actor: only uses task token encodings (last M rows) to output per-task logits over actions
    - Critic: mean-pools all tokens to output a scalar V(s)
    """

    def __init__(
        self,
        action_dim: int,
        backbone: Optional[StateEncodingPipeline] = None,
        token_dim: Optional[int] = None,
    ):
        super().__init__()

        self.backbone = backbone or StateEncodingPipeline()
        # StateEncodingPipeline outputs GlobalParameter.MLP_OutputDim; infer from module.
        inferred_dim = getattr(self.backbone, "transformer_input_dim", None)
        self.token_dim = int(token_dim or inferred_dim or 64)

        self.actor_head = nn.Linear(self.token_dim, int(action_dim))
        self.critic_head = nn.Linear(self.token_dim, 1)

    def forward(self, node_states: torch.Tensor, task_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (task_logits, value).

        task_logits: [M, action_dim]
        value: []
        """
        out = self.backbone(node_states=node_states, task_features=task_features)
        encoded = out["encoded"]  # [N+M, d]
        num_nodes = int(node_states.shape[0])
        num_tasks = int(task_features.shape[0])

        if num_tasks > 0:
            task_tokens = encoded[num_nodes : num_nodes + num_tasks]
            task_logits = self.actor_head(task_tokens)
        else:
            task_logits = encoded.new_zeros((0, self.actor_head.out_features))

        pooled = encoded.mean(dim=0) if encoded.numel() > 0 else encoded.new_zeros((self.token_dim,))
        value = self.critic_head(pooled).squeeze(-1)
        return task_logits, value


class CentralizedTransformerPPOPolicy:
    """Centralized PPO for variable-length multi-task scheduling per slot.

    Each slot is treated as a single PPO timestep with a *joint* action vector:
      a_t = [a_t^1, ..., a_t^M] (one discrete action per ready task)

    We store the *normalized* joint log-prob as mean_i log pi(a_t^i | s_t).
    """

    def __init__(
        self,
        action_nodes: Sequence[str],
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        train_epochs: int = 4,
        minibatch_size: int = 16,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        deterministic: bool = False,
        device: Optional[str] = None,
        debug_logprob_stats: bool = False,
    ):
        self.action_nodes = list(action_nodes)
        self.action_dim = len(self.action_nodes)

        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_ratio = float(clip_ratio)
        self.train_epochs = int(train_epochs)
        self.minibatch_size = int(minibatch_size)
        self.vf_coef = float(vf_coef)
        self.ent_coef = float(ent_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.deterministic = bool(deterministic)
        self.debug_logprob_stats = bool(debug_logprob_stats)

        # Debug running stats (Welford) for stability checking when M varies.
        self._dbg_n = 0
        self._dbg_m_mean = 0.0
        self._dbg_m_m2 = 0.0
        self._dbg_lpm_mean = 0.0
        self._dbg_lpm_m2 = 0.0

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = CentralizedTransformerActorCritic(action_dim=self.action_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=float(lr))

        self.rollout: List[RolloutStep] = []

    def act(self, node_state_np: np.ndarray, task_feat_np: np.ndarray) -> Tuple[List[int], float, float]:
        """Select a destination action for each ready task.

        Returns:
          actions: list[int] length M
                    logprob_mean: float (mean over tasks)
          value: float V(s)
        """
        self.model.eval()
        with torch.no_grad():
            node_states = torch.from_numpy(node_state_np).to(self.device, dtype=torch.float32)
            task_feats = torch.from_numpy(task_feat_np).to(self.device, dtype=torch.float32)

            logits, value = self.model(node_states=node_states, task_features=task_feats)
            if logits.shape[0] == 0:
                return [], 0.0, float(value.item())

            dist = Categorical(logits=logits)
            if self.deterministic:
                actions_t = torch.argmax(logits, dim=-1)
            else:
                actions_t = dist.sample()

            per_task_logprob = dist.log_prob(actions_t)  # [M]
            m = int(per_task_logprob.numel())
            logprob_mean = per_task_logprob.mean() if m > 0 else torch.zeros((), dtype=per_task_logprob.dtype)

            if self.debug_logprob_stats:
                # Online running stats across act() calls (Welford).
                self._dbg_n += 1
                n = float(self._dbg_n)

                m_val = float(m)
                lpm_val = float(logprob_mean.item())

                dm = m_val - self._dbg_m_mean
                self._dbg_m_mean += dm / n
                self._dbg_m_m2 += dm * (m_val - self._dbg_m_mean)

                dlpm = lpm_val - self._dbg_lpm_mean
                self._dbg_lpm_mean += dlpm / n
                self._dbg_lpm_m2 += dlpm * (lpm_val - self._dbg_lpm_mean)

                m_var = (self._dbg_m_m2 / n) if self._dbg_n > 1 else 0.0
                lpm_var = (self._dbg_lpm_m2 / n) if self._dbg_n > 1 else 0.0

                # Per-task logprob stats for this act() call.
                per_mu = float(per_task_logprob.mean().item()) if m > 0 else 0.0
                per_var = float(per_task_logprob.var(unbiased=False).item()) if m > 1 else 0.0
                print(
                    "[PPO act] "
                    f"M={m}, "
                    f"logprob_mean={lpm_val:.6f}, "
                    f"running(M_mean={self._dbg_m_mean:.3f}, M_var={m_var:.3f}; "
                    f"lpm_mean={self._dbg_lpm_mean:.6f}, lpm_var={lpm_var:.6f}), "
                    f"per_task_logprob_mean={per_mu:.6f}, per_task_logprob_var={per_var:.6f}"
                )

            return actions_t.tolist(), float(logprob_mean.item()), float(value.item())

    def store_step(
        self,
        node_state_np: np.ndarray,
        task_feat_np: np.ndarray,
        actions: Sequence[int],
        *,
        logprob_mean: float,
        value: float,
        reward: float,
        done: bool,
    ) -> None:
        """Store one PPO timestep.

        Expects `logprob_mean` already normalized by ready task count M.
        """
        node_states = torch.from_numpy(node_state_np).to(self.device, dtype=torch.float32)
        task_feats = torch.from_numpy(task_feat_np).to(self.device, dtype=torch.float32)
        act_t = torch.tensor(list(actions), dtype=torch.int64, device=self.device)
        self.rollout.append(
            RolloutStep(
                node_states=node_states,
                task_features=task_feats,
                actions=act_t,
                old_logprob_mean=torch.tensor(float(logprob_mean), dtype=torch.float32, device=self.device),
                old_value=torch.tensor(float(value), dtype=torch.float32, device=self.device),
                reward=float(reward),
                done=bool(done),
            )
        )

    def _compute_gae(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (advantages, returns) for the current rollout.

        Output shapes: [T], [T]
        """
        T = len(self.rollout)
        rewards = torch.tensor([s.reward for s in self.rollout], dtype=torch.float32, device=self.device)
        values = torch.stack([s.old_value for s in self.rollout], dim=0).to(self.device)
        dones = torch.tensor([1.0 if s.done else 0.0 for s in self.rollout], dtype=torch.float32, device=self.device)

        adv = torch.zeros((T,), dtype=torch.float32, device=self.device)
        last_gae = 0.0
        last_value = 0.0

        for t in reversed(range(T)):
            nonterminal = 1.0 - dones[t]
            next_value = last_value if t == T - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * next_value * nonterminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * nonterminal * last_gae
            adv[t] = last_gae
            last_value = values[t]

        ret = adv + values
        adv = (adv - adv.mean()) / (adv.std(unbiased=False).clamp_min(1e-6))
        return adv, ret

    def update(self) -> dict:
        if not self.rollout:
            return {"updated": False}

        self.model.train()
        adv, ret = self._compute_gae()

        indices = torch.randperm(len(self.rollout), device=self.device)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_samples = 0

        for _ in range(self.train_epochs):
            for start in range(0, len(self.rollout), self.minibatch_size):
                mb_idx = indices[start : start + self.minibatch_size]
                if mb_idx.numel() == 0:
                    continue

                actor_losses = []
                critic_losses = []
                entropies = []

                for j in mb_idx.tolist():
                    step = self.rollout[j]
                    logits, value_pred = self.model(step.node_states, step.task_features)

                    # Joint logprob/entropy.
                    # - logprob uses MEAN over tasks: mean_i log pi(a_i|s)
                    # - entropy keeps MEAN over tasks as before
                    if logits.shape[0] == 0:
                        new_logprob_mean = torch.zeros((), dtype=torch.float32, device=self.device)
                        entropy = torch.zeros((), dtype=torch.float32, device=self.device)
                    else:
                        dist = Categorical(logits=logits)
                        new_logprob_mean = dist.log_prob(step.actions).mean()
                        entropy = dist.entropy().mean()

                    ratio = torch.exp(new_logprob_mean - step.old_logprob_mean)
                    a = adv[j]
                    unclipped = ratio * a
                    clipped = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * a
                    actor_loss = -torch.min(unclipped, clipped)

                    critic_loss = 0.5 * (value_pred - ret[j]).pow(2)

                    actor_losses.append(actor_loss)
                    critic_losses.append(critic_loss)
                    entropies.append(entropy)

                actor_loss = torch.stack(actor_losses).mean()
                critic_loss = torch.stack(critic_losses).mean()
                entropy = torch.stack(entropies).mean()

                loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_actor_loss += float(actor_loss.item()) * int(mb_idx.numel())
                total_critic_loss += float(critic_loss.item()) * int(mb_idx.numel())
                total_entropy += float(entropy.item()) * int(mb_idx.numel())
                total_samples += int(mb_idx.numel())

        self.rollout.clear()

        denom = max(1, total_samples)
        return {
            "updated": True,
            "actor_loss": total_actor_loss / denom,
            "critic_loss": total_critic_loss / denom,
            "entropy": total_entropy / denom,
            "samples": int(total_samples),
        }
