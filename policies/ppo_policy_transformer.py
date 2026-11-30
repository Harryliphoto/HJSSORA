import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal
from typing import Optional, Tuple, Dict, Iterator, List
import numpy as np
import os
import random

# 如果你项目里已经有 weight_init，就删掉下面这个
def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight)
        nn.init.zeros_(m.bias)

def discounted_cumsum(x: np.ndarray, discount: float) -> np.ndarray:
    """
    Compute discounted cumulative sums of vectors.
    y[t] = x[t] + discount*x[t+1] + discount^2*x[t+2] + ...
    """
    y = np.zeros_like(x, dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(x))):
        running = x[t] + discount * running
        y[t] = running
    return y

class TokenPPOBuffer:
    """
    PPO rollout buffer for variable-length token states and hybrid actions:
      - tokens_t: (N_t, D)
      - action_dis_t: (N_t,)  int64  (destination for each task token)
      - action_con_t: (N_t,)  float32 (order score for each task token)

    Stores per-timestep scalars:
      - reward_t, value_t
      - logp_dis_old_tok_buf, logp_con_old_tok_buf: per-token logprob under old policy

    Training stage:
      - get(batch_size) dynamically pads (tokens/actions) within each mini-batch to Nmax_batch
        and returns mask for valid tokens.
    """
        
    def __init__(self, size, gamma=0.99, lam=0.95, device="cpu", dtype_tokens=torch.float32):
        self.max_size = int(size)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.device = device
        self.dtype_tokens = dtype_tokens

        self.tokens_buf: List[Optional[torch.Tensor]] = [None] * self.max_size
        # centralized critic input per step (e.g., pooled global embedding)
        self.global_state_buf: List[Optional[torch.Tensor]] = [None] * self.max_size
        self.act_dis_buf: List[Optional[torch.Tensor]] = [None] * self.max_size
        self.act_con_buf: List[Optional[torch.Tensor]] = [None] * self.max_size

        self.rew_buf = np.zeros(self.max_size, dtype=np.float32)
        self.val_buf = np.zeros(self.max_size, dtype=np.float32)

        # per-token old logp（每步一个变长向量）
        self.logp_dis_old_tok_buf: List[Optional[torch.Tensor]] = [None] * self.max_size
        self.logp_con_old_tok_buf: List[Optional[torch.Tensor]] = [None] * self.max_size

        self.adv_buf = np.zeros(self.max_size, dtype=np.float32)
        self.ret_buf = np.zeros(self.max_size, dtype=np.float32)

        self.ptr = 0
        self.path_start_idx = 0
        self.token_dim: Optional[int] = None
        self.global_state_dim: Optional[int] = None

    @staticmethod
    def _pad_1d_int(seqs: List[torch.Tensor], pad_value: int = 0):
        B = len(seqs)
        Nmax = max(int(x.shape[0]) for x in seqs)
        padded = torch.full((B, Nmax), pad_value, dtype=torch.long)
        mask = torch.zeros((B, Nmax), dtype=torch.float32)
        for i, x in enumerate(seqs):
            n = int(x.shape[0])
            padded[i, :n] = x.long()
            mask[i, :n] = 1.0
        return padded, mask

    @staticmethod
    def _pad_1d_float(seqs: List[torch.Tensor], pad_value: float = 0.0):
        B = len(seqs)
        Nmax = max(int(x.shape[0]) for x in seqs)
        padded = torch.full((B, Nmax), float(pad_value), dtype=torch.float32)
        mask = torch.zeros((B, Nmax), dtype=torch.float32)
        for i, x in enumerate(seqs):
            n = int(x.shape[0])
            padded[i, :n] = x.float()
            mask[i, :n] = 1.0
        return padded, mask

    def _pad_tokens(self, seqs: List[torch.Tensor]):
        assert self.token_dim is not None
        B = len(seqs)
        D = self.token_dim
        Nmax = max(int(x.shape[0]) for x in seqs)
        tokens_pad = torch.zeros((B, Nmax, D), dtype=self.dtype_tokens)
        mask = torch.zeros((B, Nmax), dtype=torch.float32)
        for i, x in enumerate(seqs):
            n = int(x.shape[0])
            tokens_pad[i, :n, :] = x.to(dtype=self.dtype_tokens)
            mask[i, :n] = 1.0
        return tokens_pad, mask

    def _pad_actions(self, dis_list: List[torch.Tensor], con_list: List[torch.Tensor]):
        a_dis_pad, mask_dis = self._pad_1d_int(dis_list, pad_value=0)
        B = len(con_list)
        Nmax = a_dis_pad.shape[1]
        a_con_pad = torch.zeros((B, Nmax), dtype=torch.float32)
        mask_con = torch.zeros((B, Nmax), dtype=torch.float32)
        for i, x in enumerate(con_list):
            n = int(x.shape[0])
            a_con_pad[i, :n] = x.float()
            mask_con[i, :n] = 1.0
        mask = mask_dis * mask_con
        return a_dis_pad, a_con_pad, mask

    def store(
        self,
        tokens: torch.Tensor,             # (N,D)
        global_state: Optional[torch.Tensor],  # (G,) centralized critic input for this slot
        action_dis: torch.Tensor,         # (N,)
        action_con: torch.Tensor,         # (N,)
        logp_dis_old_tok: torch.Tensor,   # (N,)
        logp_con_old_tok: torch.Tensor,   # (N,)
        value: float,
        reward: float,
    ):
        assert self.ptr < self.max_size
        assert tokens.dim() == 2
        assert action_dis.dim() == 1 and action_con.dim() == 1
        assert tokens.shape[0] == action_dis.shape[0] == action_con.shape[0]
        assert logp_dis_old_tok.shape == action_dis.shape
        assert logp_con_old_tok.shape == action_con.shape

        if self.token_dim is None:
            self.token_dim = int(tokens.shape[1])
        else:
            assert int(tokens.shape[1]) == self.token_dim

        # Backward-compatible fallback: if caller doesn't provide global_state,
        # use a simple mean-pooling over tokens.
        if global_state is None:
            global_state = tokens.mean(dim=0)

        assert global_state.dim() == 1
        if self.global_state_dim is None:
            self.global_state_dim = int(global_state.shape[0])
        else:
            assert int(global_state.shape[0]) == self.global_state_dim

        self.tokens_buf[self.ptr] = tokens.detach().to("cpu")
        self.global_state_buf[self.ptr] = global_state.detach().to("cpu")
        self.act_dis_buf[self.ptr] = action_dis.detach().to("cpu")
        self.act_con_buf[self.ptr] = action_con.detach().to("cpu")

        self.logp_dis_old_tok_buf[self.ptr] = logp_dis_old_tok.detach().to("cpu")
        self.logp_con_old_tok_buf[self.ptr] = logp_con_old_tok.detach().to("cpu")

        self.rew_buf[self.ptr] = float(reward)
        self.val_buf[self.ptr] = float(value)

        self.ptr += 1

    def finish_path(self, last_val: float = 0.0):
        path_slice = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.rew_buf[path_slice], float(last_val)).astype(np.float32)
        vals = np.append(self.val_buf[path_slice], float(last_val)).astype(np.float32)

        deltas = rews[:-1] + self.gamma * vals[1:] - vals[:-1]
        self.adv_buf[path_slice] = discounted_cumsum(deltas, self.gamma * self.lam)
        self.ret_buf[path_slice] = discounted_cumsum(rews, self.gamma)[:-1]

        self.path_start_idx = self.ptr

    def get(self, batch_size: int, shuffle: bool = True):
        assert self.ptr == self.max_size
        assert self.path_start_idx == self.ptr

        idxs = np.arange(self.max_size)
        if shuffle:
            np.random.shuffle(idxs)

        adv = self.adv_buf.copy()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for start in range(0, self.max_size, batch_size):
            mb_idx = idxs[start:start + batch_size]

            tokens_list = [self.tokens_buf[i] for i in mb_idx]
            gstate_list = [self.global_state_buf[i] for i in mb_idx]
            dis_list    = [self.act_dis_buf[i] for i in mb_idx]
            con_list    = [self.act_con_buf[i] for i in mb_idx]
            ld_list     = [self.logp_dis_old_tok_buf[i] for i in mb_idx]
            lc_list     = [self.logp_con_old_tok_buf[i] for i in mb_idx]

            # (B,G)
            global_state = torch.stack([x for x in gstate_list], dim=0).to(self.device)

            tokens_pad, mask_tok = self._pad_tokens(tokens_list)
            a_dis_pad, a_con_pad, mask_act = self._pad_actions(dis_list, con_list)

            logp_dis_old_pad, mask_ld = self._pad_1d_float(ld_list, 0.0)
            logp_con_old_pad, mask_lc = self._pad_1d_float(lc_list, 0.0)

            mask = (mask_tok * mask_act * mask_ld * mask_lc).to(self.device)

            yield {
                "tokens": tokens_pad.to(self.device),
                "global_state": global_state,
                "mask": mask,
                "act_dis": a_dis_pad.to(self.device),
                "act_con": a_con_pad.to(self.device),

                # per-token old logp
                "logp_dis_old_tok": logp_dis_old_pad.to(self.device),
                "logp_con_old_tok": logp_con_old_pad.to(self.device),

                "adv": torch.as_tensor(adv[mb_idx], device=self.device, dtype=torch.float32),
                "ret": torch.as_tensor(self.ret_buf[mb_idx], device=self.device, dtype=torch.float32),
                "val": torch.as_tensor(self.val_buf[mb_idx], device=self.device, dtype=torch.float32),
            }
    
    def reset(self):
        """
        Reset buffer pointers and stored data (call after finishing updates for an epoch).
        Safe for future changes like partial epochs / early stop.
        """
        self.ptr = 0
        self.path_start_idx = 0

        # variable-length tensors
        self.tokens_buf = [None] * self.max_size
        self.global_state_buf = [None] * self.max_size
        self.act_dis_buf = [None] * self.max_size
        self.act_con_buf = [None] * self.max_size

        # per-token old logp
        self.logp_dis_old_tok_buf = [None] * self.max_size
        self.logp_con_old_tok_buf = [None] * self.max_size

        # scalar arrays
        self.rew_buf.fill(0.0)
        self.val_buf.fill(0.0)
        self.adv_buf.fill(0.0)
        self.ret_buf.fill(0.0)

        # inferred dim
        self.token_dim = None
        self.global_state_dim = None


class Token_ActorCriticHybrid(nn.Module):
    """
    Token-based Hybrid Actor-Critic for:
      - Discrete offloading destination per task token
      - Continuous priority score per task token (TD-side transmission ordering)
      - Critic value for the whole state
    """
    def __init__(
        self,
        token_dim: int,
        global_state_dim: Optional[int],
        act_dim: int,
        hidden_dim,
        init_log_std: float,
        critic_use_token_pool_fallback: bool = True,
    ):
        super().__init__()
        self.act_dim = act_dim
        self.token_dim = int(token_dim)
        self.global_state_dim = int(global_state_dim) if global_state_dim is not None else None
        self.critic_use_token_pool_fallback = bool(critic_use_token_pool_fallback)

        # If critic expects global_state_dim != token_dim but caller omits global_state,
        # project pooled token embedding into the critic input space.
        self._critic_token_to_global: Optional[nn.Module] = None
        if (
            self.critic_use_token_pool_fallback
            and self.global_state_dim is not None
            and self.global_state_dim != self.token_dim
        ):
            self._critic_token_to_global = nn.Linear(self.token_dim, self.global_state_dim)

        # log_std
        self.log_std = nn.Parameter(torch.tensor(float(init_log_std), dtype=torch.float32))

        critic_in_dim = self.global_state_dim if self.global_state_dim is not None else self.token_dim
        self.critic_mlp = nn.Sequential(
            nn.Linear(critic_in_dim, hidden_dim[0]), nn.Tanh(),
            nn.Linear(hidden_dim[0], hidden_dim[1]), nn.Tanh(),
            nn.Linear(hidden_dim[1], hidden_dim[2]), nn.Tanh(),
            nn.Linear(hidden_dim[2], 1),
        )

        self.actor_dis_mlp = nn.Sequential(
            nn.Linear(self.token_dim, hidden_dim[0]), nn.Tanh(),
            nn.Linear(hidden_dim[0], hidden_dim[1]), nn.Tanh(),
            nn.Linear(hidden_dim[1], hidden_dim[2]), nn.Tanh(),
            nn.Linear(hidden_dim[2], act_dim),
        )

        self.actor_con_mlp = nn.Sequential(
            nn.Linear(self.token_dim, hidden_dim[0]), nn.Tanh(),
            nn.Linear(hidden_dim[0], hidden_dim[1]), nn.Tanh(),
            nn.Linear(hidden_dim[1], hidden_dim[2]), nn.Tanh(),
            nn.Linear(hidden_dim[2], 1),
        )

    @staticmethod
    def _ensure_batch(tokens: torch.Tensor, mask: Optional[torch.Tensor]):
        if tokens.dim() == 2:
            tokens = tokens.unsqueeze(0)
            if mask is not None and mask.dim() == 1:
                mask = mask.unsqueeze(0)
        return tokens, mask

    @staticmethod
    def _ensure_batch_global_state(global_state: Optional[torch.Tensor]):
        """Ensure global_state is shaped (B,G) when provided."""
        if global_state is None:
            return None
        if global_state.dim() == 1:
            global_state = global_state.unsqueeze(0)
        return global_state

    @staticmethod
    def _masked_mean(tokens: torch.Tensor, mask: Optional[torch.Tensor]):
        if mask is None:
            return tokens.mean(dim=1)
        m = mask.unsqueeze(-1).float()
        denom = m.sum(dim=1).clamp_min(1.0)
        return (tokens * m).sum(dim=1) / denom

    def _std(self):
        # ✅ clamp log_std 再 exp
        log_std = self.log_std.clamp(np.log(0.01), np.log(1.0))
        return torch.exp(log_std)

    @torch.no_grad()
    def act(
        self,
        tokens: torch.Tensor,
        global_state: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ):
        squeeze_back = (tokens.dim() == 2 and (mask is None or mask.dim() == 1))
        tokens, mask = self._ensure_batch(tokens, mask)

        global_state = self._ensure_batch_global_state(global_state)
        if global_state is None:
            if not self.critic_use_token_pool_fallback:
                raise ValueError("global_state is required when critic_use_token_pool_fallback=False")
            critic_in = self._masked_mean(tokens, mask)
            if self._critic_token_to_global is not None:
                critic_in = self._critic_token_to_global(critic_in)
        else:
            critic_in = global_state

        value = self.critic_mlp(critic_in).squeeze(-1)  # (B,)

        logits = self.actor_dis_mlp(tokens)          # (B,N,A)
        dist_dis = Categorical(logits=logits)
        action_dis = logits.argmax(dim=-1) if deterministic else dist_dis.sample()
        logp_dis = dist_dis.log_prob(action_dis)     # (B,N)

        mean = self.actor_con_mlp(tokens).squeeze(-1)  # (B,N)
        std = self._std()
        dist_con = Normal(mean, std)
        action_con = mean if deterministic else dist_con.rsample()
        logp_con = dist_con.log_prob(action_con)       # (B,N)

        if mask is not None:
            bmask = mask.bool()
            logp_dis = torch.where(bmask, logp_dis, torch.zeros_like(logp_dis))
            logp_con = torch.where(bmask, logp_con, torch.zeros_like(logp_con))
            action_dis = torch.where(bmask, action_dis, torch.zeros_like(action_dis))
            action_con = torch.where(bmask, action_con, torch.zeros_like(action_con))

        if squeeze_back:
            return value.squeeze(0), action_dis.squeeze(0), action_con.squeeze(0), logp_dis.squeeze(0), logp_con.squeeze(0)
        return value, action_dis, action_con, logp_dis, logp_con

    def evaluate_actions(self, tokens, global_state, action_dis, action_con, mask=None):
        # 用于 PPO update：返回 value、logp、entropy
        tokens, mask = self._ensure_batch(tokens, mask)
        global_state = self._ensure_batch_global_state(global_state)
        if action_dis.dim() == 1: action_dis = action_dis.unsqueeze(0)
        if action_con.dim() == 1: action_con = action_con.unsqueeze(0)

        if global_state is None:
            if not self.critic_use_token_pool_fallback:
                raise ValueError("global_state is required when critic_use_token_pool_fallback=False")
            critic_in = self._masked_mean(tokens, mask)
            if self._critic_token_to_global is not None:
                critic_in = self._critic_token_to_global(critic_in)
        else:
            critic_in = global_state
        value = self.critic_mlp(critic_in).squeeze(-1)  # (B,)

        logits = self.actor_dis_mlp(tokens)
        dist_dis = Categorical(logits=logits)
        logp_dis = dist_dis.log_prob(action_dis.long())
        ent_dis  = dist_dis.entropy()

        mean = self.actor_con_mlp(tokens).squeeze(-1)
        std = self._std()
        dist_con = Normal(mean, std)
        logp_con = dist_con.log_prob(action_con)
        ent_con  = dist_con.entropy()

        if mask is not None:
            bmask = mask.bool()
            logp_dis = torch.where(bmask, logp_dis, torch.zeros_like(logp_dis))
            logp_con = torch.where(bmask, logp_con, torch.zeros_like(logp_con))
            ent_dis  = torch.where(bmask, ent_dis,  torch.zeros_like(ent_dis))
            ent_con  = torch.where(bmask, ent_con,  torch.zeros_like(ent_con))

        return value, logp_dis, logp_con, ent_dis, ent_con

class PPOPolicyHybrid:
    """
    Token-level PPO for hybrid actions:
      - discrete destination per token
      - continuous score per token
      - value per time-slot (pooled from tokens)

    It uses:
      - TokenPPOBuffer: stores per-token old logp vectors and pads in minibatch
      - Token_ActorCriticHybrid.evaluate_actions: returns per-token logp & entropy and scalar value
    """

    def __init__(
        self,
        encoded_state_dim: int,
        act_dim: int,
        hidden_dim,
        lr_actor: float,
        lr_critic: float,
        lr_decay_rate: float,
        buffer_size: int,
        target_kl_dis: float,
        target_kl_con: float,
        gamma: float,
        lam: float,
        epochs_update: int,
        v_iters: int,
        eps_clip: float,
        max_norm: float,
        coeff_entropy: float,
        random_seed: int,
        device: str,
        lr_std: float,
        init_log_std: float,
        global_state_dim: Optional[int] = None,
        critic_use_token_pool_fallback: bool = True,
        if_use_activec_selection=None,  # 保留接口，不在 token 版里使用
        init_bonus=None,                # 保留接口，不在 token 版里使用
    ):
        self.device = device
        self.gamma = float(gamma)
        self.lam = float(lam)

        self.epochs_update = int(epochs_update)
        self.v_iters = int(v_iters)
        self.eps_clip = float(eps_clip)
        self.max_norm = float(max_norm)
        self.coeff_entropy = float(coeff_entropy)

        self.target_kl_dis = float(target_kl_dis)
        self.target_kl_con = float(target_kl_con)

        self.random_seed = int(random_seed)
        self._set_random_seeds(self.random_seed)

        # --- Buffer ---
        # 你已经实现的 TokenPPOBuffer
        self.buffer = TokenPPOBuffer(
            size=buffer_size,
            gamma=self.gamma,
            lam=self.lam,
            device=self.device,
            dtype_tokens=torch.float32,
        )

        # --- Networks ---
        self.agent = Token_ActorCriticHybrid(
            token_dim=encoded_state_dim,
            global_state_dim=global_state_dim,
            act_dim=act_dim,
            hidden_dim=hidden_dim,
            init_log_std=init_log_std,
            critic_use_token_pool_fallback=critic_use_token_pool_fallback,
        ).to(self.device)
        self.agent.apply(weight_init)

        self.agent_old = Token_ActorCriticHybrid(
            token_dim=encoded_state_dim,
            global_state_dim=global_state_dim,
            act_dim=act_dim,
            hidden_dim=hidden_dim,
            init_log_std=init_log_std,
            critic_use_token_pool_fallback=critic_use_token_pool_fallback,
        ).to(self.device)
        self.agent_old.load_state_dict(self.agent.state_dict())

        # --- Optimizers ---
        # 注意：你的网络里是 actor_con_mlp / actor_dis_mlp / critic_mlp + log_std
        self.optimizer_actor_dis = torch.optim.Adam(
            self.agent.actor_dis_mlp.parameters(),
            lr=lr_actor
        )

        self.optimizer_actor_con = torch.optim.Adam(
            [
                {"params": self.agent.actor_con_mlp.parameters(), "lr": lr_actor * 1.5},
                {"params": [self.agent.log_std], "lr": lr_std},
            ]
        )

        self.optimizer_critic = torch.optim.Adam(
            self.agent.critic_mlp.parameters(),
            lr=lr_critic
        )

        # --- LR schedulers（对齐 HPPO 风格：指数衰减） ---
        self.lr_scheduler_actor_dis = torch.optim.lr_scheduler.ExponentialLR(
            optimizer=self.optimizer_actor_dis, gamma=lr_decay_rate
        )
        self.lr_scheduler_actor_con = torch.optim.lr_scheduler.ExponentialLR(
            optimizer=self.optimizer_actor_con, gamma=lr_decay_rate
        )
        self.lr_scheduler_critic = torch.optim.lr_scheduler.ExponentialLR(
            optimizer=self.optimizer_critic, gamma=lr_decay_rate
        )

        # value loss（HPPO 用 SmoothL1Loss）
        self.loss_v = nn.SmoothL1Loss(reduction="mean")

    # -------------------- Utils --------------------
    def _set_random_seeds(self, seed: int):
        os.environ["PYTHONHASHSEED"] = str(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.cuda.manual_seed(seed)

    @staticmethod
    def _masked_mean_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x: (B,N)
        mask: (B,N) float/bool
        return: (B,) masked mean over N
        """
        m = mask.float()
        denom = m.sum(dim=1).clamp_min(1.0)
        return (x * m).sum(dim=1) / denom

    # -------------------- Rollout API --------------------
    @torch.no_grad()
    def select_action(
        self,
        tokens: "np.ndarray | torch.Tensor",
        global_state: Optional["np.ndarray | torch.Tensor"] = None,
        mask: Optional["np.ndarray | torch.Tensor"] = None,
        deterministic: bool = False,
    ):
        """
        对齐 HPPO 的 PPO_Hybrid.select_action 风格：
        返回：
          value: 标量
          (action_dis, action_con): (N,), (N,)
          (logp_dis, logp_con): (N,), (N,)  —— per-token old logp(供 buffer.store)
        """
        if not torch.is_tensor(tokens):
            tokens = torch.as_tensor(tokens, dtype=torch.float32)
        tokens = tokens.to(self.device)

        if global_state is not None and (not torch.is_tensor(global_state)):
            global_state = torch.as_tensor(global_state, dtype=torch.float32)
        global_state = global_state.to(self.device) if global_state is not None else None

        if mask is not None and (not torch.is_tensor(mask)):
            mask = torch.as_tensor(mask, dtype=torch.float32)
        mask = mask.to(self.device) if mask is not None else None

        value, a_dis, a_con, logp_dis, logp_con = self.agent_old.act(
            tokens, global_state=global_state, mask=mask, deterministic=deterministic
        )

        # act() 已做 squeeze_back，输出应为 (N,)
        return (
            float(value.detach().cpu().item()) if value.numel() == 1 else float(value.mean().detach().cpu().item()),
            (a_dis.detach().cpu().numpy(), a_con.detach().cpu().numpy()),
            (logp_dis.detach().cpu().numpy(), logp_con.detach().cpu().numpy()),
        )

    def store_transition(self,
                         tokens: torch.Tensor,
                         global_state: Optional[torch.Tensor],
                         action_dis: torch.Tensor,
                         action_con: torch.Tensor,
                         logp_dis_old_tok: torch.Tensor,
                         logp_con_old_tok: torch.Tensor,
                         value: float,
                         reward: float):
        """
        只是个便捷封装：直接喂给 TokenPPOBuffer.store()
        """
        self.buffer.store(
            tokens=tokens,
            global_state=global_state,
            action_dis=action_dis,
            action_con=action_con,
            logp_dis_old_tok=logp_dis_old_tok,
            logp_con_old_tok=logp_con_old_tok,
            value=value,
            reward=reward,
        )

    def finish_path(self, last_val: float = 0.0):
        self.buffer.finish_path(last_val=last_val)

    # -------------------- PPO losses --------------------
    def _compute_loss_pi_token(self, batch: dict):
        """
        per-token PPO:token 维度算 ratio+clip, 然后 masked mean(每个 time slot 一个 adv)
        return: loss_dis, loss_con, kl_dis, kl_con(标量)
        """
        tokens = batch["tokens"]                 # (B,N,D)
        global_state = batch["global_state"]     # (B,G)
        mask   = batch["mask"]                   # (B,N)
        act_dis = batch["act_dis"]               # (B,N)
        act_con = batch["act_con"]               # (B,N)
        adv = batch["adv"]                       # (B,)
        old_logp_dis = batch["logp_dis_old_tok"] # (B,N)
        old_logp_con = batch["logp_con_old_tok"] # (B,N)

        # 当前策略评估
        value, logp_dis, logp_con, ent_dis, ent_con = self.agent.evaluate_actions(
            tokens, global_state, act_dis, act_con, mask=mask
        )  # value:(B,), others:(B,N)

        adv_tok = adv.unsqueeze(1)  # (B,1) -> broadcast

        # ---- discrete head ----
        ratio_dis = torch.exp(logp_dis - old_logp_dis)  # (B,N)
        surr1_dis = ratio_dis * adv_tok
        surr2_dis = torch.clamp(ratio_dis, 1 - self.eps_clip, 1 + self.eps_clip) * adv_tok
        surr_dis = torch.min(surr1_dis, surr2_dis)  # (B,N)

        # entropy 只加在离散头（对齐 HPPO）
        # loss = -E[ surr + coeff * entropy ]
        per_sample_dis = -self._masked_mean_2d(surr_dis + self.coeff_entropy * ent_dis, mask)
        loss_pi_dis = per_sample_dis.mean()

        # ---- continuous head ----
        ratio_con = torch.exp(logp_con - old_logp_con)  # (B,N)
        surr1_con = ratio_con * adv_tok
        surr2_con = torch.clamp(ratio_con, 1 - self.eps_clip, 1 + self.eps_clip) * adv_tok
        surr_con = torch.min(surr1_con, surr2_con)
        per_sample_con = -self._masked_mean_2d(surr_con, mask)
        loss_pi_con = per_sample_con.mean()

        # ---- KL (per-token mean) ----
        # approx KL ≈ E[ logp_old - logp_new ]
        kl_dis = self._masked_mean_2d(old_logp_dis - logp_dis, mask).mean().item()
        kl_con = self._masked_mean_2d(old_logp_con - logp_con, mask).mean().item()

        return loss_pi_dis, loss_pi_con, kl_dis, kl_con

    def _compute_loss_v(self, batch: dict):
        tokens = batch["tokens"]
        global_state = batch["global_state"]
        mask   = batch["mask"]
        ret    = batch["ret"]   # (B,)

        # 复用 evaluate_actions 里的 value（也可以单独 forward critic）
        value, _, _, _, _ = self.agent.evaluate_actions(
            tokens, global_state, batch["act_dis"], batch["act_con"], mask=mask
        )
        return self.loss_v(value, ret)

    # -------------------- Update --------------------
    def update(self, batch_size: int):
        """
        对齐 HPPO 的 PPO_Hybrid.update 风格(epoch 内多次 minibatch 更新 + KL early stop)
        关键不同：为了避免“双 backward 报错”，这里一次 backward 处理两个 actor loss。
        """
        pi_loss_dis_epoch = 0.0
        pi_loss_con_epoch = 0.0
        v_loss_epoch = 0.0
        kl_dis_epoch = 0.0
        kl_con_epoch = 0.0
        num_updates = 0

        for _ in range(self.epochs_update):
            for batch in self.buffer.get(batch_size=batch_size, shuffle=True):

                # -------- actor losses (one backward) --------
                self.optimizer_actor_dis.zero_grad(set_to_none=True)
                self.optimizer_actor_con.zero_grad(set_to_none=True)

                loss_pi_dis, loss_pi_con, kl_dis, kl_con = self._compute_loss_pi_token(batch)

                # KL early stop: 只把未超阈值的 head 纳入总 loss
                total_actor_loss = 0.0
                do_dis = (kl_dis < self.target_kl_dis)
                do_con = (kl_con < self.target_kl_con)

                if do_dis:
                    total_actor_loss = total_actor_loss + loss_pi_dis
                if do_con:
                    total_actor_loss = total_actor_loss + loss_pi_con

                # 如果两个都被 early stop，则跳过 actor 更新
                if (do_dis or do_con):
                    total_actor_loss.backward()

                    # 分别裁剪并 step
                    if do_dis:
                        torch.nn.utils.clip_grad_norm_(self.agent.actor_dis_mlp.parameters(),
                                                       norm_type=2, max_norm=self.max_norm)
                        self.optimizer_actor_dis.step()
                    else:
                        pass

                    if do_con:
                        # 连续头参数 + log_std
                        params_con = list(self.agent.actor_con_mlp.parameters()) + [self.agent.log_std]
                        torch.nn.utils.clip_grad_norm_(params_con, norm_type=2, max_norm=self.max_norm)
                        self.optimizer_actor_con.step()
                    else:
                        pass

                # -------- critic update --------
                for _vi in range(max(1, self.v_iters)):
                    self.optimizer_critic.zero_grad(set_to_none=True)
                    v_loss = self._compute_loss_v(batch)
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.agent.critic_mlp.parameters(),
                                                   norm_type=2, max_norm=self.max_norm)
                    self.optimizer_critic.step()

                # -------- logging --------
                pi_loss_dis_epoch += float(loss_pi_dis.item())
                pi_loss_con_epoch += float(loss_pi_con.item())
                v_loss_epoch += float(v_loss.item())
                kl_dis_epoch += float(kl_dis)
                kl_con_epoch += float(kl_con)
                num_updates += 1

        # epoch mean
        if num_updates > 0:
            pi_loss_dis_epoch /= num_updates
            pi_loss_con_epoch /= num_updates
            v_loss_epoch /= num_updates
            kl_dis_epoch /= num_updates
            kl_con_epoch /= num_updates

        # lr decay
        self.lr_scheduler_actor_dis.step()
        self.lr_scheduler_actor_con.step()
        self.lr_scheduler_critic.step()

        # sync old policy
        self.agent_old.load_state_dict(self.agent.state_dict())

        # reset buffer
        self.buffer.reset()

        # 返回给训练脚本做记录（可选）
        return {
            "loss_pi_dis": pi_loss_dis_epoch,
            "loss_pi_con": pi_loss_con_epoch,
            "loss_v": v_loss_epoch,
            "kl_dis": kl_dis_epoch,
            "kl_con": kl_con_epoch,
        }

    # -------------------- Save / Load --------------------
    def save(self, checkpoint_path: str):
        torch.save(self.agent_old.state_dict(), checkpoint_path)

    def load(self, checkpoint_path: str):
        sd = torch.load(checkpoint_path, map_location=lambda storage, loc: storage)
        self.agent_old.load_state_dict(sd)
        self.agent.load_state_dict(sd)
