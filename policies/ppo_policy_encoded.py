"""PPO Policy with Encoded State Input (from StateEncodingPipeline).

This variant accepts encoded states from the StateEncodingPipeline (already 
contains transformer-encoded node and task embeddings) and makes batch offloading 
decisions for all ready tasks in a time slot.

Key differences from ppo_policy.py:
- Accepts encoded_states as torch.Tensor (embeddings from transformer)
- One decision per time slot for all ready tasks
- Stores batch trajectory: (encoded_state, actions_list, slot_reward)
- Each task in batch is still treated as a 1-step episode
"""

import random
from dataclasses import dataclass
from typing import Generator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


class PPOBufferEncoded:
    """PPOBuffer for encoded state inputs with priority ordering.
    
    Designed for batch slot-wise trajectories:
    - One trajectory per time slot containing decisions for multiple tasks
    - All tasks in a slot share the same slot_reward
    - Each task is treated as 1-step episode
    - Stores both discrete actions (node selection) and priority scores (ordering)
    """

    def __init__(
        self, 
        encoded_state_dim: int, 
        size: int, 
        gamma: float, 
        lam: float, 
        device: torch.device
    ):
        # State: store as flattened tensor from encoded embeddings
        self.state_buf = torch.zeros((size, encoded_state_dim), dtype=torch.float32, device=device)
        # Action: for batch decisions, store as action per task (variable length)
        # We'll use a list to handle variable-length action sequences
        self.action_buf: List[List[int]] = []
        # Priority: store priority scores for ordering
        self.priority_buf = torch.zeros((size,), dtype=torch.float32, device=device)
        
        self.adv_buf = torch.zeros((size,), dtype=torch.float32, device=device)
        self.rew_buf = torch.zeros((size,), dtype=torch.float32, device=device)
        self.ret_buf = torch.zeros((size,), dtype=torch.float32, device=device)
        self.val_buf = torch.zeros((size,), dtype=torch.float32, device=device)
        self.logp_buf = torch.zeros((size,), dtype=torch.float32, device=device)
        # Old priority scores for importance sampling
        self.old_priority_buf = torch.zeros((size,), dtype=torch.float32, device=device)

        self.gamma = float(gamma)
        self.lam = float(lam)
        self.ptr = 0
        self.path_start_idx = 0
        self.max_size = int(size)
        self.device = device
        
        # Running statistics for reward normalization
        self.reward_mean = 0.0
        self.reward_var = 1.0
        self.reward_count = 0

    def store_batch_decision(
        self, 
        encoded_state: torch.Tensor,  # Shape: (encoded_dim,)
        actions: List[int],            # Actions (should be [single_action])
        priority_score: float,         # Priority score for ordering
        reward: float,                 # Slot reward (shared by all tasks)
        values: List[float],           # Value (should be [single_value])
        logps: List[float],            # Log probability (should be [single_logp])
    ) -> None:
        """Store one task decision (part of a batch).
        
        Args:
            encoded_state: Encoded embedding for this task, shape (encoded_dim,)
            actions: Single action in list form, e.g., [2]
            priority_score: Priority score for this task's ordering
            reward: Slot-level reward
            values: Single value in list form, e.g., [0.5]
            logps: Single log prob in list form, e.g., [-0.3]
        """
        if len(actions) == 0 or len(actions) != 1:
            return
        
        # Normalize reward using running statistics
        reward = self._normalize_reward(reward)
        
        if len(values) != 1 or len(logps) != 1:
            raise ValueError(
                f"Expected single values/logps, got {len(values)}/{len(logps)}"
            )
        
        if self.ptr >= self.max_size:
            raise RuntimeError(
                f"PPOBufferEncoded overflow: ptr={self.ptr}, max_size={self.max_size}"
            )
        
        # Store this task's individual encoded state and decision
        self.state_buf[self.ptr] = encoded_state.detach().clone()
        self.action_buf.append(actions)
        self.priority_buf[self.ptr] = float(priority_score)
        self.rew_buf[self.ptr] = float(reward)
        self.val_buf[self.ptr] = float(values[0])
        self.logp_buf[self.ptr] = float(logps[0])
        self.ptr += 1

    def finish_path(self, last_val: float = 0.0) -> None:
        """Compute GAE advantages and returns for the trajectory."""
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

    def get(self, batch_size: int) -> Generator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None, None]:
        """Yield mini-batches: (state, act, adv, ret, logp, priority).
        
        Now includes priority scores for training the priority network.
        """
        if self.ptr == 0:
            return

        state = self.state_buf[: self.ptr]
        # Flatten action list to 1D tensor
        act_list = [self.action_buf[i][0] for i in range(self.ptr)]
        act = torch.tensor(act_list, dtype=torch.int64, device=self.device)
        adv = self.adv_buf[: self.ptr]
        ret = self.ret_buf[: self.ptr]
        logp = self.logp_buf[: self.ptr]
        priority = self.priority_buf[: self.ptr]

        # Normalize advantages
        adv = (adv - adv.mean()) / (adv.std(unbiased=False).clamp_min(1e-6))

        indices = torch.randperm(self.ptr, device=self.device)
        for start in range(0, self.ptr, batch_size):
            mb_idx = indices[start : start + batch_size]
            if mb_idx.numel() < batch_size:
                break
            yield state[mb_idx], act[mb_idx], adv[mb_idx], ret[mb_idx], logp[mb_idx], priority[mb_idx]

    def clear(self) -> None:
        self.ptr = 0
        self.path_start_idx = 0
        self.action_buf.clear()
    
    def _normalize_reward(self, reward: float) -> float:
        """Normalize reward using running mean and variance (Welford's algorithm)."""
        # Update running statistics
        self.reward_count += 1
        delta = reward - self.reward_mean
        self.reward_mean += delta / self.reward_count
        delta2 = reward - self.reward_mean
        self.reward_var += delta * delta2
        
        # Compute std with small epsilon to avoid division by zero
        std = (self.reward_var / max(1, self.reward_count - 1)) ** 0.5 + 1e-8
        
        # Normalize: (reward - mean) / std
        normalized = (reward - self.reward_mean) / std
        return normalized


class DiscreteActorCriticEncoded(nn.Module):
    """Actor-Critic for encoded state input with dual networks.
    
    This network combines:
    1. Discrete actor: Outputs offloading decisions (which node for each task)
    2. Priority actor: Outputs priority scores for task offloading order
    3. Critic: Outputs value estimates for state
    """
    
    def __init__(self, encoded_state_dim: int, act_dim: int, hidden_size: int = 256):
        super().__init__()
        
        # Shared feature extractor
        self.shared_net = nn.Sequential(
            nn.Linear(encoded_state_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )

        # Discrete actor: Select target node for offloading
        self.actor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, act_dim),
        )
        
        # Priority actor: Score for offloading order (continuous)
        # Output single score per task for ranking
        self.priority_actor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),  # Single priority score
        )

        # Critic: Value function
        self.critic = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, encoded_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning shared features and all outputs.
        
        Args:
            encoded_state: Tensor of shape (batch, encoded_state_dim) or (encoded_state_dim,)
        
        Returns:
            features: Shared feature representation
            action_logits: Logits for discrete node selection
            priority_scores: Scores for task priority/ordering
        """
        features = self.shared_net(encoded_state)
        action_logits = self.actor(features)
        priority_scores = self.priority_actor(features).squeeze(-1)
        
        return features, action_logits, priority_scores

    def policy_dist(self, encoded_state: torch.Tensor) -> Categorical:
        """Get categorical distribution for discrete actions.
        
        Args:
            encoded_state: Tensor of shape (batch, encoded_state_dim) or (encoded_state_dim,)
        
        Returns:
            Categorical distribution over nodes
        """
        _, action_logits, _ = self.forward(encoded_state)
        return Categorical(logits=action_logits)

    def priority_score(self, encoded_state: torch.Tensor) -> torch.Tensor:
        """Get priority scores for task ordering.
        
        Args:
            encoded_state: Tensor of shape (batch, encoded_state_dim) or (encoded_state_dim,)
        
        Returns:
            Priority scores for each task, shape (batch,) or scalar
        """
        _, _, priority_scores = self.forward(encoded_state)
        return priority_scores

    def value(self, encoded_state: torch.Tensor) -> torch.Tensor:
        """Get value estimates.
        
        Args:
            encoded_state: Tensor of shape (batch, encoded_state_dim) or (encoded_state_dim,)
        
        Returns:
            Value estimates, shape (batch,) or scalar
        """
        features = self.shared_net(encoded_state)
        return self.critic(features).squeeze(-1)


class PPOPolicyEncoded:
    """PPO policy for encoded state inputs from StateEncodingPipeline.
    
    Usage:
        # During simulation
        actions, logps, values = policy.act_batch_encoded(
            encoded_states=encoded_states,  # Tensor from StateEncodingPipeline
            num_action_options=num_nodes
        )
        
        # Store trajectory
        policy.store_transition_batch_encoded(
            encoded_states=encoded_states,
            actions=actions,
            logps=logps,
            values=values,
            reward=slot_reward
        )
        
        # Periodically update
        policy.update()
    """

    def __init__(
        self,
        encoded_state_dim: int,
        num_actions: int,
        lr: float = 1e-4,
        hidden_size: int = 256,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        buffer_size: int = 4096,
        clip_ratio: float = 0.2,
        train_epochs: int = 10,
        minibatch_size: int = 64,
        target_kl: float = 0.01,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        deterministic: bool = False,
        device: Optional[str] = None,
    ):
        """Initialize PPO policy for encoded states.
        
        Args:
            encoded_state_dim: Dimension of encoded state from StateEncodingPipeline
            num_actions: Number of action choices (nodes)
            lr: Learning rate
            hidden_size: Hidden layer size for actor-critic networks
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            buffer_size: Size of experience buffer
            clip_ratio: PPO clipping ratio
            train_epochs: Training epochs per update
            minibatch_size: Mini-batch size for training
            target_kl: Target KL divergence for early stopping
            vf_coef: Value function loss coefficient
            ent_coef: Entropy bonus coefficient
            max_grad_norm: Max gradient norm for clipping
            deterministic: Use deterministic policy (argmax) if True
            device: Device to use ("cuda" or "cpu")
        """
        self.encoded_state_dim = int(encoded_state_dim)
        self.num_actions = int(num_actions)
        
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

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = DiscreteActorCriticEncoded(
            encoded_state_dim, num_actions, hidden_size=hidden_size
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        self.buffer = PPOBufferEncoded(
            encoded_state_dim=self.encoded_state_dim,
            size=self.buffer_size,
            gamma=self.gamma,
            lam=self.gae_lambda,
            device=self.device,
        )

    @torch.no_grad()
    def act_batch_encoded(
        self,
        encoded_states: torch.Tensor,  # Shape: (num_ready_tasks, encoded_state_dim)
        num_ready_tasks: int,
    ) -> Tuple[List[int], List[float], List[float], List[float]]:
        """Make batch decisions for all ready tasks in a slot.
        
        Returns both discrete actions (node selection) and priority scores (ordering).
        
        Args:
            encoded_states: Task-only encoded states, shape (num_ready_tasks, encoded_state_dim)
            num_ready_tasks: Number of ready tasks (should match batch size of encoded_states)
        
        Returns:
            actions: List of action indices (node choices) for each task
            logps: List of log probabilities for each action
            values: List of value estimates for each task's state
            priority_scores: List of priority scores for task ordering
        """
        if encoded_states.dim() == 1:
            # Single task, add batch dimension
            encoded_states = encoded_states.unsqueeze(0)
        
        assert encoded_states.shape[0] == num_ready_tasks, \
            f"Batch size mismatch: encoded_states.shape[0]={encoded_states.shape[0]}, num_ready_tasks={num_ready_tasks}"
        
        assert encoded_states.shape[1] == self.encoded_state_dim, \
            f"State dimension mismatch: {encoded_states.shape[1]} vs {self.encoded_state_dim}"
        
        encoded_states = encoded_states.to(self.device)
        
        # Get discrete actions (node selection)
        dist = self.model.policy_dist(encoded_states)
        values = self.model.value(encoded_states)
        
        # Get priority scores for task ordering
        priority_scores = self.model.priority_score(encoded_states)

        if self.deterministic:
            actions = torch.argmax(dist.probs, dim=-1)
        else:
            actions = dist.sample()

        logps = dist.log_prob(actions)

        # Convert to list and ensure always returns lists (even for single element)
        actions_list = actions.tolist() if isinstance(actions.tolist(), list) else [actions.tolist()]
        logps_list = logps.tolist() if isinstance(logps.tolist(), list) else [logps.tolist()]
        values_list = values.tolist() if isinstance(values.tolist(), list) else [values.tolist()]
        priority_scores_list = priority_scores.tolist() if isinstance(priority_scores.tolist(), list) else [priority_scores.tolist()]
        
        return actions_list, logps_list, values_list, priority_scores_list

    def store_transition_batch_encoded(
        self,
        encoded_states: torch.Tensor,      # Shape: (num_tasks, encoded_state_dim)
        actions: List[int],                # Actions for each task
        logps: List[float],                # Old log probabilities (from act time)
        values: List[float],               # Old values (from act time)
        priority_scores: List[float],      # Priority scores for ordering
        reward: float,                     # Slot-level reward
    ) -> None:
        """Store batch trajectory from one time slot (each task separately).
        
        This stores transitions for each task individually, preserving task-specific
        encoded states. This is the correct way to handle per-task decisions within
        a slot-level reward.
        
        Args:
            encoded_states: Batch of encoded states, shape (num_tasks, encoded_state_dim)
            actions: List of actions taken (one per task)
            logps: List of old log probabilities (one per task)
            values: List of old value estimates (one per task)
            priority_scores: List of priority scores (one per task) for ordering
            reward: Slot-level reward (shared by all tasks in this slot)
        """
        if len(actions) == 0:
            return
        
        if encoded_states.dim() == 1:
            encoded_states = encoded_states.unsqueeze(0)
        
        if len(actions) != encoded_states.shape[0]:
            raise ValueError(
                f"Actions length {len(actions)} != encoded_states batch size {encoded_states.shape[0]}"
            )
        
        if len(priority_scores) != len(actions):
            raise ValueError(
                f"Priority scores length {len(priority_scores)} != actions length {len(actions)}"
            )
        
        # Store each task's decision separately (preserving its encoded state)
        # All tasks in this slot share the same slot_reward
        for i in range(len(actions)):
            task_encoded_state = encoded_states[i]  # Individual task encoding
            
            self.buffer.store_batch_decision(
                encoded_state=task_encoded_state,
                actions=[actions[i]],  # Single action for this task
                priority_score=priority_scores[i],  # Priority score for this task
                reward=reward,  # Slot-level reward
                values=[values[i]],  # Value for this task
                logps=[logps[i]],  # Log prob for this task
            )
        
        # Mark end of time slot trajectory
        self.buffer.finish_path(last_val=0.0)

    def update(self) -> Tuple[float, float]:
        """Perform PPO update step with dual networks.
        
        Trains both:
        1. Discrete actor for node selection
        2. Priority actor for task ordering
        
        Returns:
            Tuple of (policy_loss, priority_loss)
        """
        if self.buffer.ptr == 0:
            return 0.0, 0.0

        total_policy_loss = 0.0
        total_priority_loss = 0.0
        total_updates = 0

        effective_minibatch = min(self.minibatch_size, self.buffer.ptr)
        for _ in range(self.train_epochs):
            for mb_state, mb_act, mb_adv, mb_ret, mb_old_logp, mb_priority in self.buffer.get(effective_minibatch):
                # Train discrete action network (PPO)
                dist = self.model.policy_dist(mb_state)
                new_logp = dist.log_prob(mb_act)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - mb_old_logp)
                clipped_ratio = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio)
                policy_loss = -(torch.min(ratio * mb_adv, clipped_ratio * mb_adv)).mean()

                value = self.model.value(mb_state)
                value_loss = 0.5 * (mb_ret - value).pow(2).mean()

                discrete_loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

                # Train priority network (continuous) using MSE loss for ordering
                # Priority scores are used to rank tasks for submission order
                # We train it to produce higher scores for more important tasks
                priority_pred = self.model.priority_score(mb_state)
                # Use advantage as target: higher advantage = should have higher priority
                priority_target = mb_adv.detach()  # Use advantage to guide priority learning
                priority_loss = 0.5 * (priority_pred - priority_target).pow(2).mean()

                # Combined loss
                total_loss = discrete_loss + 0.1 * priority_loss  # Weight priority loss appropriately

                approx_kl = (mb_old_logp - new_logp).mean().item()
                if self.target_kl > 0 and approx_kl > 1.5 * self.target_kl:
                    break

                self.optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                if self.max_grad_norm > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_policy_loss += discrete_loss.item()
                total_priority_loss += priority_loss.item()
                total_updates += 1

        self.buffer.clear()
        if total_updates == 0:
            return float("nan"), float("nan")
        return total_policy_loss / total_updates, total_priority_loss / total_updates

    def save(self, path: str) -> None:
        """Save model and optimizer checkpoint."""
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        """Load model and optimizer checkpoint."""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
