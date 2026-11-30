"""Frozen independent trajectories and reproducible external channel inputs."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager, ExitStack
import hashlib
import random
from unittest.mock import patch

import numpy as np
import torch


def digest(value):
    h = hashlib.sha256()
    def visit(v):
        if isinstance(v, torch.Tensor):
            a = v.detach().cpu().contiguous().numpy()
            h.update(str((a.shape, a.dtype)).encode()); h.update(a.tobytes())
        elif isinstance(v, np.ndarray):
            h.update(str((v.shape, v.dtype)).encode())
            if v.dtype == object:
                for x in v.flat:
                    visit(x)
            else:
                h.update(v.tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=str):
                h.update(str(k).encode()); visit(v[k])
        elif isinstance(v, (list, tuple, deque)):
            h.update(str(len(v)).encode())
            for x in v:
                visit(x)
        elif hasattr(v, '__dict__'):
            visit(vars(v))
        else:
            h.update(repr(v).encode())
    visit(value)
    return h.hexdigest()


def learning_digest(policies, cache):
    """Weights, optimizers, learning counters and *active* replay content.

    Excludes allowed transient history/request state and train/eval mode flags.
    """
    payload = {}
    for name, p in policies.items():
        payload[name] = dict(weights=p.policy.state_dict(), optimizer=p.policy.optim.state_dict(),
            buffer=p.buffer._meta[:len(p.buffer)] if len(p.buffer) else None,
            buffer_len=len(p.buffer), transitions=p._episode_transitions, ret_rms=vars(p.policy.ret_rms))
    if cache is not None:
        payload['cache'] = dict(
            modules={k: getattr(cache, k).state_dict() for k in
                ('eval_net', 'target_net', 'global_eval_net', 'global_target_net') if getattr(cache, k) is not None},
            optimizers={k: getattr(cache, k).state_dict() for k in ('optimizer', 'global_optimizer') if getattr(cache, k) is not None},
            replay=list(cache._replay), global_replay=list(cache._global_replay), counter=cache.learn_step_counter)
    return digest(payload)


@contextmanager
def frozen_evaluation(policies, cache):
    """Explicitly block every update and replay write in the original episode."""
    def noop(*args, **kwargs):
        return {}
    with ExitStack() as stack:
        modules, old_modes = [], []
        for p in policies.values():
            stack.enter_context(patch.object(p, 'deterministic', True))
            for method in ('reset_episode', 'store_transition', 'finish_episode', 'update'):
                stack.enter_context(patch.object(p, method, noop))
            modules.extend([p.actor, p.critic])
        if cache is not None:
            stack.enter_context(patch.object(cache, 'epsilon', 0.0))
            for method in ('learn', 'learn_global', 'store_transition', 'store_transition_global'):
                stack.enter_context(patch.object(cache, method, noop))
            modules.extend(getattr(cache, k) for k in ('eval_net', 'target_net', 'global_eval_net', 'global_target_net')
                           if getattr(cache, k) is not None)
        flags = [(parameter, parameter.requires_grad) for m in modules for parameter in m.parameters()]
        for m in modules:
            old_modes.append(m.training); m.eval()
        for parameter, _ in flags:
            parameter.requires_grad_(False)
        try:
            with torch.no_grad():
                yield
        finally:
            for parameter, flag in flags:
                parameter.requires_grad_(flag)
            for m, mode in zip(modules, old_modes):
                m.train(mode)


def reset_cache_transients(cache):
    cache._history.clear()
    cache._global_history.clear()
    cache._latest_request_counts.clear()
    cache._latest_miss_counts.clear()


@contextmanager
def external_channel(env, seed, time_step):
    """Evaluation-only PRF by trajectory/slot/TD/ES, independent of policy RNG.

    Keeps the original exponential fading distribution. The same link in the
    same slot receives the same value even if policies consume different RNGs.
    """
    from zoo.node import WirelessNode
    trace = {}
    def refresh(node, access_nodes):
        slot = int(round(float(env.controller.now) / time_step))
        node.current_slot_fading.clear()
        for access in access_nodes:
            key = f'{seed}:{slot}:{node.name}:{access.name}'
            number = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
            value = random.Random(number).expovariate(1.0)
            node.current_slot_fading[access.name] = value
            # Keep one digest per slot to bound memory during long drains.
            trace.setdefault(slot, {})[f'{node.name}:{access.name}'] = value
    with patch.object(WirelessNode, 'refresh_slot_fading', refresh):
        yield trace
