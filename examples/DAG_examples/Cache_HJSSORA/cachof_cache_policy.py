from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import json
import math

import numpy as np

from core.GlobalParameter import GlobalParameter


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(result):
        return float(default)
    return result


def _top_items(score_map: Mapping[str, float], limit: int = 3) -> List[Tuple[str, float]]:
    filtered = [
        (str(key), float(value))
        for key, value in score_map.items()
        if math.isfinite(float(value)) and float(value) > 0.0
    ]
    filtered.sort(key=lambda item: item[1], reverse=True)
    return filtered[: max(1, int(limit))]


@dataclass
class CacheSelectionResult:
    selected_services: List[str]
    used_capacity: float
    residual_capacity: float
    utility_sum: float


class CachOfCachingPolicy:
    """CachOf-style dynamic service caching baseline.

    The policy updates edge cache contents once per frame by combining:
    - historical request popularity tracked with EMA
    - current priority-weighted ready-task demand
    - optional neighbor-cache redundancy penalty
    - per-node 0-1 knapsack service selection
    """

    def __init__(
        self,
        *,
        service_categories: Optional[Sequence[str]] = None,
        service_sizes: Optional[Mapping[str, float]] = None,
        alpha: float = 0.5,
        rho: float = 0.8,
        beta: float = 0.2,
        priority_mode: str = "slack",
        knapsack_mode: str = "auto",
        enable_collaboration: bool = True,
        normalize_history: bool = False,
        normalize_demand: bool = False,
        normalize_utility: bool = False,
        neighbor_map: Optional[Mapping[str, Sequence[str]]] = None,
        verbose: bool = False,
        debug_top_k: int = 3,
        dp_capacity_limit: int = 20000,
        dp_service_limit: int = 64,
        default_app_ddl: float = 12.0,
        log_fn: Optional[Callable[..., None]] = None,
    ) -> None:
        self.service_categories = list(
            service_categories
            if service_categories is not None
            else GlobalParameter.get_default_service_categories()
        )
        raw_sizes = service_sizes if service_sizes is not None else GlobalParameter.get_service_sizes()
        self.service_sizes = {
            str(service): max(0.0, _safe_float(size))
            for service, size in dict(raw_sizes).items()
            if str(service) in self.service_categories
        }
        self._service_index = {service: idx for idx, service in enumerate(self.service_categories)}

        self.alpha = min(max(float(alpha), 0.0), 1.0)
        self.rho = min(max(float(rho), 0.0), 0.999999)
        self.beta = max(0.0, float(beta))
        self.priority_mode = str(priority_mode).strip().lower()
        self.knapsack_mode = str(knapsack_mode).strip().lower()
        if self.knapsack_mode not in {"auto", "dp", "greedy"}:
            raise ValueError(f"Unsupported knapsack mode: {knapsack_mode}")

        self.enable_collaboration = bool(enable_collaboration)
        self.normalize_history = bool(normalize_history)
        self.normalize_demand = bool(normalize_demand)
        self.normalize_utility = bool(normalize_utility)
        self.verbose = bool(verbose)
        self.debug_top_k = max(1, int(debug_top_k))
        self.dp_capacity_limit = max(1, int(dp_capacity_limit))
        self.dp_service_limit = max(1, int(dp_service_limit))
        self.default_app_ddl = max(1e-6, float(default_app_ddl))
        self._log_fn = log_fn if log_fn is not None else print

        self.neighbor_map: Dict[str, List[str]] = {
            str(node): sorted({str(neighbor) for neighbor in neighbors if str(neighbor) != str(node)})
            for node, neighbors in (neighbor_map or {}).items()
        }

        self._historical_popularity: Dict[str, Dict[str, float]] = {}
        self._last_observed_demand: Dict[str, Dict[str, float]] = {}
        self._prev_cache_indicator: Dict[str, Dict[str, int]] = {}
        self._critical_path_cache: Dict[str, Dict[str, float]] = {}

        self.last_cache_indicator: Dict[str, Dict[str, int]] = {}
        self.last_debug_info: Dict[str, Dict[str, object]] = {}

    def reset_episode(self) -> None:
        self._historical_popularity.clear()
        self._last_observed_demand.clear()
        self._prev_cache_indicator.clear()
        self._critical_path_cache.clear()
        self.last_cache_indicator.clear()
        self.last_debug_info.clear()

    def set_request_context(
        self,
        request_counts_by_node: Optional[Mapping[str, Mapping[str, float]]],
        cache_indicator_by_node: Optional[Mapping[str, Mapping[str, int]]] = None,
    ) -> None:
        self._last_observed_demand = self._normalize_counter_map(request_counts_by_node)
        self._prev_cache_indicator = {
            str(node_name): {
                str(service): int(value)
                for service, value in dict(service_indicator).items()
            }
            for node_name, service_indicator in (cache_indicator_by_node or {}).items()
        }

    def update_cache(self, frame_idx: int, system_state: Mapping[str, object]) -> Dict[str, object]:
        self._critical_path_cache.clear()
        cache_nodes = list(system_state.get("cache_nodes", []) or [])
        ready_tasks_by_node = dict(system_state.get("ready_tasks_by_node", {}) or {})
        now = _safe_float(system_state.get("now", 0.0))
        max_node_cpu_freq = max(1.0, _safe_float(system_state.get("max_node_cpu_freq", 1.0), 1.0))
        app_ddl = max(1e-6, _safe_float(system_state.get("app_ddl", self.default_app_ddl), self.default_app_ddl))

        external_neighbor_map = system_state.get("neighbor_map")
        if external_neighbor_map:
            self.neighbor_map = {
                str(node): sorted({str(neighbor) for neighbor in neighbors if str(neighbor) != str(node)})
                for node, neighbors in dict(external_neighbor_map).items()
            }

        self._update_historical_popularity(self._last_observed_demand)
        current_demand = self._compute_priority_weighted_service_demand(
            ready_tasks_by_node=ready_tasks_by_node,
            now=now,
            app_ddl=app_ddl,
            max_node_cpu_freq=max_node_cpu_freq,
        )

        records: List[Tuple[Any, np.ndarray]] = []
        new_indicator: Dict[str, Dict[str, int]] = {}
        debug_info: Dict[str, Dict[str, object]] = {}

        for node in cache_nodes:
            node_name = str(getattr(node, "name", ""))
            if not node_name:
                continue

            historical_scores = self._prepare_score_map(
                self._historical_popularity.get(node_name, {}),
                normalize=self.normalize_history,
            )
            demand_scores = self._prepare_score_map(
                current_demand.get(node_name, {}),
                normalize=self.normalize_demand,
            )
            fused_scores = self._fuse_scores(historical_scores, demand_scores)
            utility_scores = self._apply_collaboration_penalty(node_name, fused_scores)
            if self.normalize_utility:
                utility_scores = self._prepare_score_map(utility_scores, normalize=True)

            selection = self._select_services_for_node(
                capacity=_safe_float(getattr(node, "service_cache_capacity", 0.0)),
                utility_scores=utility_scores,
            )
            action = self._build_action(selection.selected_services)
            records.append((node, action))

            indicator = {service: int(action[idx]) for service, idx in self._service_index.items()}
            new_indicator[node_name] = indicator
            debug_info[node_name] = {
                "historical_top": _top_items(historical_scores, self.debug_top_k),
                "demand_top": _top_items(demand_scores, self.debug_top_k),
                "utility_top": _top_items(utility_scores, self.debug_top_k),
                "selected_services": list(selection.selected_services),
                "used_capacity": float(selection.used_capacity),
                "residual_capacity": float(selection.residual_capacity),
                "utility_sum": float(selection.utility_sum),
                "redundancy_count": int(
                    sum(
                        self._prev_cache_indicator.get(neighbor, {}).get(service, 0)
                        for neighbor in self.neighbor_map.get(node_name, [])
                        for service in selection.selected_services
                    )
                ),
            }
            self._emit_debug(frame_idx, node_name, debug_info[node_name])

        self.last_cache_indicator = new_indicator
        self.last_debug_info = debug_info
        return {
            "frame_idx": int(frame_idx),
            "actions": records,
            "cache_indicator": new_indicator,
            "debug": debug_info,
        }

    def apply_action(self, node: Any, action: np.ndarray) -> None:
        desired = {
            service
            for service, bit in zip(self.service_categories, list(action))
            if int(bit) == 1
        }
        current = set(getattr(node, "deployed_services", {}).keys())

        for service in sorted(current - desired):
            if hasattr(node, "evict"):
                node.evict(service)

        for service in sorted(desired - current):
            size = float(self.service_sizes.get(service, 0.0))
            if size <= 0:
                continue
            if hasattr(node, "deploy") and not node.deploy(service, size):
                raise RuntimeError(
                    f"Failed to deploy service '{service}' on node '{getattr(node, 'name', 'unknown')}'."
                )

        if not self.validate_cache_feasibility(node):
            raise RuntimeError(f"Cache selection exceeds capacity on node '{getattr(node, 'name', 'unknown')}'.")

    def save(self, path: str) -> None:
        payload = {
            "strategy": "cachof",
            "config": {
                "alpha": self.alpha,
                "rho": self.rho,
                "beta": self.beta,
                "priority_mode": self.priority_mode,
                "knapsack_mode": self.knapsack_mode,
                "enable_collaboration": self.enable_collaboration,
                "normalize_history": self.normalize_history,
                "normalize_demand": self.normalize_demand,
                "normalize_utility": self.normalize_utility,
            },
            "last_cache_indicator": self.last_cache_indicator,
            "last_debug_info": self.last_debug_info,
        }
        with open(path, "w", encoding="utf-8") as file_obj:
            json.dump(payload, file_obj, ensure_ascii=False, indent=2)

    def validate_cache_feasibility(self, node: Any) -> bool:
        capacity = _safe_float(getattr(node, "service_cache_capacity", 0.0))
        used = 0.0
        for service_name, service_size in getattr(node, "deployed_services", {}).items():
            if str(service_name) not in self._service_index:
                continue
            used += max(0.0, _safe_float(service_size))
        return used <= capacity + 1e-9

    def _normalize_counter_map(
        self,
        counter_map: Optional[Mapping[str, Mapping[str, float]]],
    ) -> Dict[str, Dict[str, float]]:
        normalized: Dict[str, Dict[str, float]] = {}
        for node_name, counter in (counter_map or {}).items():
            normalized[str(node_name)] = {}
            for service, value in dict(counter).items():
                service_name = str(service)
                if service_name not in self._service_index:
                    continue
                normalized[str(node_name)][service_name] = max(0.0, _safe_float(value))
        return normalized

    def _prepare_score_map(
        self,
        score_map: Mapping[str, float],
        *,
        normalize: bool,
    ) -> Dict[str, float]:
        prepared = {
            service: max(0.0, _safe_float(score_map.get(service, 0.0)))
            for service in self.service_categories
        }
        if not normalize:
            return prepared
        max_score = max(prepared.values(), default=0.0)
        if max_score <= 0.0:
            return prepared
        return {
            service: value / max_score
            for service, value in prepared.items()
        }

    def _update_historical_popularity(self, observed_demand: Mapping[str, Mapping[str, float]]) -> None:
        all_nodes = set(self._historical_popularity.keys()) | set(observed_demand.keys())
        for node_name in all_nodes:
            history = self._historical_popularity.setdefault(node_name, {})
            previous = observed_demand.get(node_name, {})
            for service in self.service_categories:
                history[service] = (
                    self.rho * max(0.0, _safe_float(history.get(service, 0.0)))
                    + (1.0 - self.rho) * max(0.0, _safe_float(previous.get(service, 0.0)))
                )

    def _compute_priority_weighted_service_demand(
        self,
        *,
        ready_tasks_by_node: Mapping[str, Sequence[Mapping[str, object]]],
        now: float,
        app_ddl: float,
        max_node_cpu_freq: float,
    ) -> Dict[str, Dict[str, float]]:
        demand: Dict[str, Dict[str, float]] = {
            str(node_name): {}
            for node_name in ready_tasks_by_node.keys()
        }
        for node_name, entries in ready_tasks_by_node.items():
            per_node = demand.setdefault(str(node_name), {})
            for entry in entries:
                task = entry.get("task") if isinstance(entry, Mapping) else None
                app = entry.get("app") if isinstance(entry, Mapping) else None
                if task is None:
                    continue
                service_name = self._task_service(task)
                if service_name not in self._service_index:
                    continue
                priority = self._priority_weight(
                    task=task,
                    app=app,
                    now=now,
                    app_ddl=app_ddl,
                    max_node_cpu_freq=max_node_cpu_freq,
                )
                per_node[service_name] = per_node.get(service_name, 0.0) + max(0.0, priority)
        return demand

    def _priority_weight(
        self,
        *,
        task: Any,
        app: Any,
        now: float,
        app_ddl: float,
        max_node_cpu_freq: float,
    ) -> float:
        mode = self.priority_mode
        if mode == "uniform":
            return 1.0

        if mode == "existing_priority":
            for attr_name in ("priority", "uninstall_priority", "ready_priority", "rank", "weight"):
                value = getattr(task, attr_name, None)
                numeric = _safe_float(value, default=-1.0)
                if numeric > 0.0:
                    return numeric
            metadata = getattr(task, "metadata", None)
            if isinstance(metadata, Mapping):
                for key in ("priority", "rank", "weight"):
                    numeric = _safe_float(metadata.get(key), default=-1.0)
                    if numeric > 0.0:
                        return numeric
            return 1.0

        if mode == "slack":
            deadline = self._resolve_deadline(task=task, app=app, default_deadline=app_ddl)
            start_time = -1.0
            if app is not None:
                start_time = _safe_float(getattr(app, "start_time", -1.0), -1.0)
            if start_time < 0.0:
                start_time = _safe_float(getattr(task, "generation_time", -1.0), -1.0)
            elapsed = max(0.0, now - start_time) if start_time >= 0.0 else max(0.0, now)
            remaining_time = self._estimate_remaining_time(task=task, app=app, max_node_cpu_freq=max_node_cpu_freq)
            slack = max(1e-6, deadline - elapsed)
            urgency = remaining_time / slack
            return 1.0 + min(100.0, max(0.0, urgency))

        if mode == "critical_path":
            remaining_time = self._estimate_remaining_time(task=task, app=app, max_node_cpu_freq=max_node_cpu_freq)
            return 1.0 + min(100.0, max(0.0, remaining_time))

        return 1.0

    def _resolve_deadline(self, *, task: Any, app: Any, default_deadline: float) -> float:
        task_deadline = _safe_float(getattr(task, "ddl", -1.0), -1.0)
        if task_deadline > 0.0:
            return task_deadline
        app_deadline = _safe_float(getattr(app, "ddl", -1.0), -1.0) if app is not None else -1.0
        if app_deadline > 0.0:
            return app_deadline
        return max(1e-6, float(default_deadline))

    def _estimate_remaining_time(self, *, task: Any, app: Any, max_node_cpu_freq: float) -> float:
        remaining_work = self._critical_path_work(task=task, app=app)
        return max(0.0, remaining_work / max(1.0, float(max_node_cpu_freq)))

    def _critical_path_work(self, *, task: Any, app: Any) -> float:
        own_work = max(
            0.0,
            _safe_float(getattr(task, "task_size", 0.0)) * _safe_float(getattr(task, "cycles_per_bit", 0.0)),
        )
        if app is None or not hasattr(app, "graph") or not hasattr(app, "tasks"):
            return own_work

        app_id = str(getattr(app, "application_id", id(app)))
        node_id = getattr(task, "application_node_id", None)
        if node_id is None:
            node_id = getattr(task, "id", None)
        if node_id is None:
            return own_work

        node_key = str(node_id)
        cached = self._critical_path_cache.setdefault(app_id, {})
        if node_key in cached:
            return cached[node_key]

        try:
            successors = list(app.graph.successors(node_id))
        except Exception:
            cached[node_key] = own_work
            return own_work

        best_successor = 0.0
        for successor_id in successors:
            successor_task = app.tasks.get(successor_id)
            if successor_task is None:
                continue
            best_successor = max(
                best_successor,
                self._critical_path_work(task=successor_task, app=app),
            )
        cached[node_key] = own_work + best_successor
        return cached[node_key]

    def _fuse_scores(
        self,
        historical_scores: Mapping[str, float],
        demand_scores: Mapping[str, float],
    ) -> Dict[str, float]:
        fused: Dict[str, float] = {}
        for service in self.service_categories:
            fused[service] = (
                self.alpha * max(0.0, _safe_float(historical_scores.get(service, 0.0)))
                + (1.0 - self.alpha) * max(0.0, _safe_float(demand_scores.get(service, 0.0)))
            )
        return fused

    def _apply_collaboration_penalty(
        self,
        node_name: str,
        score_map: Mapping[str, float],
    ) -> Dict[str, float]:
        if not self.enable_collaboration:
            return dict(score_map)
        neighbors = self.neighbor_map.get(str(node_name), [])
        if not neighbors:
            return dict(score_map)

        adjusted: Dict[str, float] = {}
        for service in self.service_categories:
            redundancy = sum(
                int(self._prev_cache_indicator.get(str(neighbor), {}).get(service, 0))
                for neighbor in neighbors
            )
            adjusted[service] = max(0.0, _safe_float(score_map.get(service, 0.0)) - self.beta * float(redundancy))
        return adjusted

    def _select_services_for_node(
        self,
        *,
        capacity: float,
        utility_scores: Mapping[str, float],
    ) -> CacheSelectionResult:
        positive_candidates = [
            service
            for service in self.service_categories
            if _safe_float(utility_scores.get(service, 0.0)) > 0.0 and self.service_sizes.get(service, 0.0) > 0.0
        ]
        if capacity <= 0.0 or not positive_candidates:
            return CacheSelectionResult([], 0.0, max(0.0, capacity), 0.0)

        mode = self._resolve_knapsack_mode(capacity=capacity, candidate_count=len(positive_candidates))
        if mode == "dp":
            selected = self._knapsack_dp(positive_candidates, utility_scores, capacity)
        else:
            selected = self._knapsack_greedy(positive_candidates, utility_scores, capacity)

        used_capacity = sum(self.service_sizes[service] for service in selected)
        residual_capacity = max(0.0, capacity - used_capacity)
        utility_sum = sum(max(0.0, _safe_float(utility_scores.get(service, 0.0))) for service in selected)
        return CacheSelectionResult(
            selected_services=selected,
            used_capacity=float(used_capacity),
            residual_capacity=float(residual_capacity),
            utility_sum=float(utility_sum),
        )

    def _resolve_knapsack_mode(self, *, capacity: float, candidate_count: int) -> str:
        if self.knapsack_mode in {"dp", "greedy"}:
            return self.knapsack_mode
        _, capacity_int = self._integerize_knapsack_inputs([], capacity)
        if capacity_int <= self.dp_capacity_limit and candidate_count <= self.dp_service_limit:
            return "dp"
        return "greedy"

    def _scaled_integer_values(
        self,
        values: Iterable[float],
        *,
        scale: Optional[int] = None,
    ) -> List[int]:
        actual_scale = int(scale) if scale is not None else 1
        if scale is None:
            for value in values:
                text = f"{max(0.0, _safe_float(value)):.4f}".rstrip("0").rstrip(".")
                if "." not in text:
                    continue
                decimals = len(text.split(".", 1)[1])
                actual_scale = max(actual_scale, 10 ** min(decimals, 4))
        return [max(0, int(round(max(0.0, _safe_float(value)) * actual_scale))) for value in values]

    def _integerize_knapsack_inputs(
        self,
        weights: Sequence[float],
        capacity: float,
    ) -> Tuple[List[int], int]:
        all_values = list(weights) + [capacity]
        scale = 1
        for value in all_values:
            text = f"{max(0.0, _safe_float(value)):.4f}".rstrip("0").rstrip(".")
            if "." not in text:
                continue
            decimals = len(text.split(".", 1)[1])
            scale = max(scale, 10 ** min(decimals, 4))
        int_values = self._scaled_integer_values(all_values, scale=scale)
        return int_values[:-1], int_values[-1]

    def _knapsack_dp(
        self,
        candidates: Sequence[str],
        utility_scores: Mapping[str, float],
        capacity: float,
    ) -> List[str]:
        weights, capacity_int = self._integerize_knapsack_inputs(
            [self.service_sizes[service] for service in candidates],
            capacity,
        )
        if capacity_int <= 0:
            return []

        values = [max(0.0, _safe_float(utility_scores.get(service, 0.0))) for service in candidates]
        item_count = len(candidates)
        dp = [[0.0 for _ in range(capacity_int + 1)] for _ in range(item_count + 1)]

        for item_idx in range(1, item_count + 1):
            weight = weights[item_idx - 1]
            value = values[item_idx - 1]
            for remaining in range(capacity_int + 1):
                best_without = dp[item_idx - 1][remaining]
                if weight > remaining:
                    dp[item_idx][remaining] = best_without
                    continue
                best_with = value + dp[item_idx - 1][remaining - weight]
                dp[item_idx][remaining] = max(best_without, best_with)

        selected: List[str] = []
        remaining = capacity_int
        for item_idx in range(item_count, 0, -1):
            if dp[item_idx][remaining] <= dp[item_idx - 1][remaining]:
                continue
            selected.append(candidates[item_idx - 1])
            remaining -= weights[item_idx - 1]
            if remaining <= 0:
                break
        selected.reverse()
        return selected

    def _knapsack_greedy(
        self,
        candidates: Sequence[str],
        utility_scores: Mapping[str, float],
        capacity: float,
    ) -> List[str]:
        ranked = sorted(
            candidates,
            key=lambda service: (
                max(0.0, _safe_float(utility_scores.get(service, 0.0))) / max(self.service_sizes.get(service, 0.0), 1e-9),
                max(0.0, _safe_float(utility_scores.get(service, 0.0))),
                -self.service_sizes.get(service, 0.0),
            ),
            reverse=True,
        )
        used = 0.0
        selected: List[str] = []
        for service in ranked:
            size = self.service_sizes.get(service, 0.0)
            if used + size > capacity + 1e-9:
                continue
            selected.append(service)
            used += size
        return selected

    def _build_action(self, selected_services: Sequence[str]) -> np.ndarray:
        action = np.zeros(len(self.service_categories), dtype=np.int64)
        for service in selected_services:
            service_idx = self._service_index.get(str(service))
            if service_idx is not None:
                action[service_idx] = 1
        return action

    def _task_service(self, task: Any) -> str:
        if hasattr(task, "get_service_category"):
            return str(task.get_service_category())
        return str(getattr(task, "service_category", ""))

    def _emit_debug(self, frame_idx: int, node_name: str, debug_record: Mapping[str, object]) -> None:
        if not self.verbose:
            return
        self._log_fn(
            f"[CachOf][frame={frame_idx}][node={node_name}] "
            f"hist={debug_record.get('historical_top', [])} "
            f"demand={debug_record.get('demand_top', [])} "
            f"utility={debug_record.get('utility_top', [])} "
            f"selected={debug_record.get('selected_services', [])} "
            f"used={_safe_float(debug_record.get('used_capacity', 0.0)):.2f} "
            f"residual={_safe_float(debug_record.get('residual_capacity', 0.0)):.2f}"
        )