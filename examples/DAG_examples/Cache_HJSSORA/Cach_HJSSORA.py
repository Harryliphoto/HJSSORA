"""DAG 卸载示例：随机卸载策略。

这个脚本演示“基于DAG依赖”的任务卸载:
- 使用 :class:`core.DAGGenerator.DAGGenerator` 生成一个DAG(Task + dependency edges)
- 将其转换为 :class:`core.task.Application`，利用 Task.allocate 内置的依赖检查
- 调度时只释放依赖满足的任务，并使用“随机策略”选择卸载目的节点
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import json

import networkx as nx
import numpy as np
from matplotlib import pyplot as plt

from tqdm import tqdm

from policies.DAG.tianshou_ppo_policy import TianshouPPOOffloadingPolicy
import pandas as pd
from core.GlobalParameter import GlobalParameter

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.env import Env  # noqa: E402
from core.task import Application, Task  # noqa: E402
from eval.metrics.metrics import AvgLatency  # noqa: E402
from examples.scenarios.scenario_5 import Scenario  # noqa: E402

# NOTE: service dependency encoding uses lazy torch imports,
# so importing this module is safe even when torch isn't available.
from examples.DAG_examples.service_dependency_encoding import (  # noqa: E402
    ServiceDependencySequenceEncoder,
    load_pretrained_service_dependency_gat_encoder,
)
from examples.DAG_examples.Cache_HJSSORA.cachof_cache_policy import (  # noqa: E402
    CachOfCachingPolicy,
)
from policies.DAG.d3qn_cache_policy import D3QNCachePolicy  # noqa: E402
VERBOSE = False

def _log(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)

def _is_special_task_id(task_id) -> bool:
    if not isinstance(task_id, str):
        return False
    # 兼容 namespaced id，例如 "app_0:Start"
    tail = task_id.strip().split(":")[-1]
    return tail.lower() in {"start", "exit"}


def _filter_task_info(task_info: Dict, *, exclude_special: bool = True) -> Dict:
    if not exclude_special:
        return dict(task_info)
    return {k: v for k, v in task_info.items() if not _is_special_task_id(k)}


def _reward_from_task_info(
    task_info: Sequence[float],
    task_energy_info: Sequence[float],
    *,
    ddl_ref: float,
    energy_ref: float,
) -> float:
    status = task_info[0]
    if status == 0:
        task_trans_time, task_wait_time, task_exe_time = task_info[1]
        total_time = task_trans_time + task_wait_time + task_exe_time
        task_energy = 0.0
        if len(task_energy_info) >= 3:
            task_energy = float(task_energy_info[2])
        weighted, _, _ = _normalized_weighted_latency_energy(
            avg_makespan=float(total_time),
            avg_energy=float(task_energy),
            ddl_ref=float(ddl_ref),
            energy_ref=float(energy_ref),
        )
        return -float(weighted) if math.isfinite(float(weighted)) else -1e3
    return -1e3


def _normalized_weighted_latency_energy(
    *,
    avg_makespan: float,
    avg_energy: float,
    ddl_ref: float,
    energy_ref: float,
    latency_clip: float = 50.0,
    energy_clip: float = 50.0,
) -> Tuple[float, float, float]:
    ddl_denom = max(float(ddl_ref), 1e-9)
    energy_denom = max(float(energy_ref), 1e-9)

    latency_norm = float(avg_makespan) / ddl_denom if math.isfinite(float(avg_makespan)) else float("nan")
    energy_norm = float(avg_energy) / energy_denom if math.isfinite(float(avg_energy)) else float("nan")

    if math.isfinite(latency_norm):
        latency_norm = min(latency_norm, float(latency_clip))
    if math.isfinite(energy_norm):
        energy_norm = min(energy_norm, float(energy_clip))

    if not math.isfinite(latency_norm) or not math.isfinite(energy_norm):
        return float("nan"), latency_norm, energy_norm

    weighted = float(GlobalParameter.OMEGA_1 * latency_norm + GlobalParameter.OMEGA_2 * energy_norm)
    return weighted, latency_norm, energy_norm


@dataclass
class PendingPPORecord:
    obs: Dict[str, object]
    action: int
    logp: float
    value: float
    mask: List[int]


def load_dag_template_pool(dag_dir: Path) -> List[Path]:
    """从目录加载 DAG JSON 模板池。"""
    if not dag_dir.exists() or not dag_dir.is_dir():
        raise FileNotFoundError(f"DAG template dir not found: {dag_dir}")
    candidates = sorted(dag_dir.glob("*.json"))
    if not candidates:
        raise FileNotFoundError(f"No DAG JSON templates found in: {dag_dir}")
    return candidates


def load_application_from_template(dag_json: Path, *, application_id: str, src_name: str) -> Application:
    # 读取 JSON 数据
    with open(dag_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 如果有 dag_id 但没有 application_id，将 dag_id 映射为 application_id
    if 'dag_id' in data and 'application_id' not in data:
        data['application_id'] = data['dag_id']

    # 使用传入的 application_id 覆盖（确保每个实例有唯一ID）
    data['application_id'] = application_id

    # 从修改后的字典创建应用
    app = Application.from_dict(data)
    app.auto_initialize = False

    for task_key, task in app.tasks.items():
        if not _is_special_task_id(str(task_key)):
            task.src_name = src_name
        task.id = f"{application_id}:{task_key}"

    # Start 节点作为"已完成"的哨兵，确保第1层任务可被释放
    if "Start" in app.tasks:
        app.mark_task_completed("Start")
    app.validate_dag(raise_on_error=True)
    return app


def _pick_src_node_name(scenario: Scenario) -> str:
    nodes = scenario.get_nodes()
    wireless = [name for name, node in nodes.items() if getattr(node, "flag_only_wireless", False)]
    if wireless:
        return sorted(wireless)[0]
    return sorted(nodes.keys())[0]


def _pick_action_nodes(scenario: Scenario) -> List[str]:
    nodes = scenario.get_nodes()
    action_nodes = []
    for name, node in nodes.items():
        # 通常：无线节点只负责生成任务；卸载目的地选择“有算力”的边缘/云节点
        if getattr(node, "flag_only_wireless", False):
            continue
        action_nodes.append(name)
    if not action_nodes:
        # 兜底：如果场景未标注无线/有线，则允许选择所有节点
        action_nodes = sorted(nodes.keys())
    return sorted(action_nodes)


def _node_order_from_scenario(scenario: Scenario) -> List[str]:
    if hasattr(scenario, "json_nodes") and scenario.json_nodes:
        names = [str(node.get("NodeName")) for node in scenario.json_nodes if node.get("NodeName")]
        if names:
            return names
    return sorted(scenario.get_nodes().keys())


def _eligible_action_nodes_for_task(
    scenario: Scenario,
    *,
    task: Task,
    candidate_nodes: Sequence[str],
) -> List[str]:
    required_service = task.get_service_category() if hasattr(task, "get_service_category") else getattr(task, "service_category", None)
    required_service = str(required_service) if required_service is not None else ""

    nodes = scenario.get_nodes()
    eligible: List[str] = []
    for name in candidate_nodes:
        node = nodes.get(name)
        if node is None:
            continue
        if hasattr(node, "has_service") and node.has_service(required_service):
            eligible.append(name)
    return sorted(set(eligible))


def _pick_wireless_nodes(scenario: Scenario) -> List[str]:
    nodes = scenario.get_nodes()
    wireless = [name for name, node in nodes.items() if getattr(node, "flag_only_wireless", False)]
    return sorted(wireless)


def _is_start_or_exit_service(service: str) -> bool:
    normalized = (service or "").strip().lower()
    return normalized in {"start", "exit"}


def _task_service(task: Task) -> str:
    service = task.get_service_category() if hasattr(task, "get_service_category") else getattr(task, "service_category", None)
    return str(service) if service is not None else ""


def _build_wireless_to_access_node_map(scenario: Scenario) -> Dict[str, str]:
    """构建无线 TD 到其接入 ES 的映射。"""
    nodes = scenario.get_nodes()
    mapping: Dict[str, str] = {}

    for node_name, node in nodes.items():
        if not getattr(node, "flag_only_wireless", False):
            continue
        access_node = getattr(node, "default_dst_node", None)
        if access_node is not None and getattr(access_node, "name", None) is not None:
            mapping[str(node_name)] = str(access_node.name)

    for node_name, node in nodes.items():
        if getattr(node, "flag_only_wireless", False):
            continue
        for wireless_node in getattr(node, "connected_wireless_nodes", []):
            wireless_name = str(getattr(wireless_node, "name", ""))
            if wireless_name and wireless_name not in mapping:
                mapping[wireless_name] = str(node_name)

    return mapping


def _application_id_from_task_id(task_id: str) -> str:
    if not isinstance(task_id, str):
        return ""
    if ":" not in task_id:
        return ""
    return task_id.split(":", 1)[0]


def _build_wireless_to_cache_nodes(
    scenario: Scenario,
    cache_nodes: Sequence[Any],
) -> Dict[str, List[str]]:
    """构建无线节点到其接入缓存节点(ES)的映射。"""
    mapping: Dict[str, Set[str]] = {}
    for node in cache_nodes:
        node_name = str(getattr(node, "name", ""))
        if not node_name:
            continue
        connected_wireless = getattr(node, "connected_wireless_nodes", None)
        if not connected_wireless:
            continue
        for wn in connected_wireless:
            wn_name = str(getattr(wn, "name", ""))
            if not wn_name:
                continue
            mapping.setdefault(wn_name, set()).add(node_name)
    return {k: sorted(v) for k, v in mapping.items()}


def _snapshot_cache_indicator(
    cache_nodes: Sequence[Any],
    service_categories: Sequence[str],
) -> Dict[str, Dict[str, int]]:
    """缓存指示变量 y_m^k：若节点 m 缓存服务 k，则为 1。"""
    snapshot: Dict[str, Dict[str, int]] = {}
    for node in cache_nodes:
        node_name = str(getattr(node, "name", ""))
        if not node_name:
            continue
        snapshot[node_name] = {
            str(svc): (1 if hasattr(node, "has_service") and node.has_service(str(svc)) else 0)
            for svc in service_categories
        }
    return snapshot


def _build_cache_neighbor_map(
    scenario: Scenario,
    cache_nodes: Sequence[Any],
) -> Dict[str, List[str]]:
    node_names = {
        str(getattr(node, "name", ""))
        for node in cache_nodes
        if getattr(node, "name", None) is not None
    }
    neighbors: Dict[str, Set[str]] = {node_name: set() for node_name in node_names}
    try:
        for edge_key in scenario.get_links().keys():
            if not isinstance(edge_key, tuple) or len(edge_key) < 2:
                continue
            src_name = str(edge_key[0])
            dst_name = str(edge_key[1])
            if src_name not in node_names or dst_name not in node_names or src_name == dst_name:
                continue
            neighbors.setdefault(src_name, set()).add(dst_name)
            neighbors.setdefault(dst_name, set()).add(src_name)
    except Exception:
        return {node_name: [] for node_name in sorted(node_names)}
    return {node_name: sorted(node_neighbors) for node_name, node_neighbors in neighbors.items()}


def _init_frame_request_counter(
    cache_nodes: Sequence[Any],
) -> Dict[str, Dict[str, int]]:
    return {str(getattr(node, "name", "")): {} for node in cache_nodes if getattr(node, "name", None) is not None}


def _collect_ready_tasks_for_cache(
    active_apps: Mapping[str, Dict[str, Any]],
    wireless_to_access_node: Mapping[str, str],
) -> Dict[str, List[Dict[str, Any]]]:
    ready_tasks_by_node: Dict[str, List[Dict[str, Any]]] = {}
    for app_id, record in active_apps.items():
        app = record.get("app")
        if app is None:
            continue
        submitted = record.get("submitted", set())
        ready_tasks = app.get_ready_tasks(exclude=submitted, include_special=False)
        for task in ready_tasks:
            wireless_name = str(getattr(task, "src_name", None) or record.get("src") or "")
            access_node_name = str(wireless_to_access_node.get(wireless_name, record.get("agent") or ""))
            if not access_node_name:
                continue
            ready_tasks_by_node.setdefault(access_node_name, []).append(
                {
                    "task": task,
                    "app": app,
                    "app_id": str(app_id),
                    "src": wireless_name,
                }
            )
    return ready_tasks_by_node


def build_service_dependency_counts_for_apps(
    apps: Sequence[Application],
) -> Dict[Tuple[str, str], int]:
    """将任务级 DAG 依赖映射为服务级依赖，并统计每条服务依赖的出现次数。

    规则：
    - 对每条任务依赖边 (u -> v)，取 u 任务服务 Su、v 任务服务 Sv,累加 (Su -> Sv) 计数。
    - 跳过 Start/Exit 任务节点，以及服务为 Start/Exit 的节点。
    - 跳过 Su == Sv 的自依赖（与 core.task.Application.build_service_dependency_graph 的行为一致）。
    """
    counts: Dict[Tuple[str, str], int] = {}
    for app in apps:
        for u, v in list(app.graph.edges()):
            if _is_special_task_id(str(u)) or _is_special_task_id(str(v)):
                continue
            tu = app.tasks.get(u)
            tv = app.tasks.get(v)
            if tu is None or tv is None:
                continue
            su = _task_service(tu)
            sv = _task_service(tv)
            if _is_start_or_exit_service(su) or _is_start_or_exit_service(sv):
                continue
            if su == sv:
                continue
            key = (su, sv)
            counts[key] = int(counts.get(key, 0)) + 1
    return counts


def build_service_dependency_graph_for_apps(apps: Sequence[Application]) -> "nx.DiGraph":
    """构建服务依赖图：节点=服务，边=依赖，权重=频次。"""
    counts = build_service_dependency_counts_for_apps(apps)
    graph = nx.DiGraph()
    for (u, v), cnt in counts.items():
        graph.add_edge(u, v, weight=int(cnt))
    return graph


def _build_export_metadata(scenario: Scenario, *, app_ddl: float) -> Dict[str, float]:
    es_max_cpu_freq = float("nan")
    cs_max_cpu_freq = float("nan")

    for node in scenario.get_nodes().values():
        if getattr(node, "flag_only_wireless", False):
            continue
        node_cpu_freq = float(
            getattr(node, "max_cpu_freq", getattr(node, "cpu_frequency", 0.0)) or 0.0
        )
        if getattr(node, "is_cloud", False):
            cs_max_cpu_freq = node_cpu_freq if not math.isfinite(cs_max_cpu_freq) else max(cs_max_cpu_freq, node_cpu_freq)
        else:
            es_max_cpu_freq = node_cpu_freq if not math.isfinite(es_max_cpu_freq) else max(es_max_cpu_freq, node_cpu_freq)

    return {
        "app_ddl": float(app_ddl),
        "ES_MaxCpuFreq": es_max_cpu_freq,
        "CS_MaxCpuFreq": cs_max_cpu_freq,
    }


def _format_cpu_freq(value: object) -> str:
    try:
        cpu_freq = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not math.isfinite(cpu_freq):
        return "nan"
    return f"{cpu_freq:.0f} Hz"


def _format_seconds(value: object) -> str:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not math.isfinite(seconds):
        return "nan"
    return f"{seconds:.2f} s"


def _format_export_metadata(export_metadata: Mapping[str, object]) -> str:
    return (
        f"ES MaxCpuFreq={_format_cpu_freq(export_metadata.get('ES_MaxCpuFreq'))}, "
        f"CS MaxCpuFreq={_format_cpu_freq(export_metadata.get('CS_MaxCpuFreq'))}, "
        f"DDL={_format_seconds(export_metadata.get('app_ddl'))}"
    )


def _attach_export_metadata(row: Mapping[str, object], export_metadata: Mapping[str, object]) -> Dict[str, object]:
    merged = dict(export_metadata)
    merged.update(row)
    return merged


def _save_and_plot_episode_summaries(
        *,
        episode_summaries: List[Dict[str, object]],
        episodes: int,  # 修改类型提示为 int
        arrival_prob : float,
        d3qn_lr: float,
        ppo_lr: float,
        nodes: int,
        wireless_nodes: int,
        out_dir: Path,
    export_metadata: Optional[Mapping[str, object]] = None,
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(episode_summaries)

    episodes_col = df.get("episode", pd.Series(dtype=float))  # 重命名变量避免冲突
    weighted_makeSpan_energy = pd.to_numeric(df.get("Weighted_MakeSpan_Energy", pd.Series(dtype=float)), errors="coerce")
    avg_dag_time = pd.to_numeric(df.get("dag_makespan_avg(S)", pd.Series(dtype=float)), errors="coerce")
    num_slots = df.get("num_slots", pd.Series(dtype=int)).iloc[0] if not df.empty else 0

    csv_path = out_dir / f"nodes{nodes}_wirelessnodes{wireless_nodes}_{num_slots}slots_{episodes}_episodes_{arrival_prob}_prob_{d3qn_lr}_D3QNlr_{ppo_lr}_PPOlr_summary.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(episodes_col, weighted_makeSpan_energy, linewidth=1.5)
    axes[0].set_ylabel("Weighted_MakeSpan_Energy")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(episodes_col, avg_dag_time, linewidth=1.5)
    axes[1].set_ylabel("avg_dag_completion_time (s)")
    axes[1].set_xlabel("episode")
    axes[1].grid(True, alpha=0.3)

    if not df.empty and export_metadata:
        fig.suptitle(_format_export_metadata(export_metadata))
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        fig.tight_layout()
    png_path = out_dir / f"nodes{nodes}_wirelessnodes{wireless_nodes}_{num_slots}slots_{episodes}_episodes_{arrival_prob}_prob_{d3qn_lr}_D3QNlr_{ppo_lr}_PPOlr_summary.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    return csv_path, png_path


def _round_up_to_multiple(value: int, multiple: int) -> int:
    if multiple <= 0:
        return int(value)
    return int(((int(value) + int(multiple) - 1) // int(multiple)) * int(multiple))


def _apply_td_scaling_defaults(args: argparse.Namespace) -> None:
    td_count = max(1, int(args.wireless_nodes))
    offered_load = float(td_count) * float(args.task_arrival_prob)
    if td_count < 20 and offered_load < 12.0:
        return

    legacy_defaults = {
        "cache_beta": 0.9,
        "cache_update_every": 5,
        "ppo_clip": 0.01,
        "ppo_ent": 0.02,
        "ppo_dropout": 0.1,
        "ppo_max_tasks_per_slot": 128,
        "ppo_batch_size": 64,
        "ppo_update_epochs": 1,
        "ppo_min_update_size": 64,
        "ppo_max_update_samples": 64,
        "ppo_max_grad_norm": 0.01,
        "ppo_target_kl": 0.001,
    }

    td_scale = max(1.0, float(td_count) / 20.0)
    load_scale = max(1.0, float(offered_load) / 12.0)
    scale = max(td_scale, load_scale)

    tuned_max_tasks = min(512, _round_up_to_multiple(int(math.ceil(128 * scale)), 32))
    tuned_batch_size = min(512, _round_up_to_multiple(int(math.ceil(128 * scale)), 32))
    tuned_min_update = min(4096, max(tuned_batch_size * 2, _round_up_to_multiple(int(math.ceil(256 * scale)), 32)))
    tuned_max_samples = min(4096, max(tuned_min_update * 2, _round_up_to_multiple(int(math.ceil(1024 * scale)), 64)))
    tuned_update_epochs = 2 if scale < 1.35 else 3
    tuned_clip = 0.05
    tuned_ent = 0.01 if scale < 1.35 else 0.005
    tuned_dropout = 0.05
    tuned_grad_norm = 0.5
    tuned_target_kl = 0.01
    tuned_cache_update_every = max(8, int(math.ceil(5 * min(scale, 2.0))))
    tuned_cache_beta = 0.6

    changed: List[str] = []

    if float(args.cache_beta) == legacy_defaults["cache_beta"]:
        args.cache_beta = tuned_cache_beta
        changed.append(f"cache_beta={args.cache_beta}")
    if int(args.cache_update_every) == legacy_defaults["cache_update_every"]:
        args.cache_update_every = tuned_cache_update_every
        changed.append(f"cache_update_every={args.cache_update_every}")

    if float(args.ppo_clip) == legacy_defaults["ppo_clip"]:
        args.ppo_clip = tuned_clip
        changed.append(f"ppo_clip={args.ppo_clip}")
    if float(args.ppo_ent) == legacy_defaults["ppo_ent"]:
        args.ppo_ent = tuned_ent
        changed.append(f"ppo_ent={args.ppo_ent}")
    if float(args.ppo_dropout) == legacy_defaults["ppo_dropout"]:
        args.ppo_dropout = tuned_dropout
        changed.append(f"ppo_dropout={args.ppo_dropout}")
    if int(args.ppo_max_tasks_per_slot) == legacy_defaults["ppo_max_tasks_per_slot"]:
        args.ppo_max_tasks_per_slot = tuned_max_tasks
        changed.append(f"ppo_max_tasks_per_slot={args.ppo_max_tasks_per_slot}")
    if int(args.ppo_batch_size) == legacy_defaults["ppo_batch_size"]:
        args.ppo_batch_size = tuned_batch_size
        changed.append(f"ppo_batch_size={args.ppo_batch_size}")
    if int(args.ppo_update_epochs) == legacy_defaults["ppo_update_epochs"]:
        args.ppo_update_epochs = tuned_update_epochs
        changed.append(f"ppo_update_epochs={args.ppo_update_epochs}")
    if int(args.ppo_min_update_size) == legacy_defaults["ppo_min_update_size"]:
        args.ppo_min_update_size = tuned_min_update
        changed.append(f"ppo_min_update_size={args.ppo_min_update_size}")
    if int(args.ppo_max_update_samples) == legacy_defaults["ppo_max_update_samples"]:
        args.ppo_max_update_samples = tuned_max_samples
        changed.append(f"ppo_max_update_samples={args.ppo_max_update_samples}")
    if float(args.ppo_max_grad_norm) == legacy_defaults["ppo_max_grad_norm"]:
        args.ppo_max_grad_norm = tuned_grad_norm
        changed.append(f"ppo_max_grad_norm={args.ppo_max_grad_norm}")
    if float(args.ppo_target_kl) == legacy_defaults["ppo_target_kl"]:
        args.ppo_target_kl = tuned_target_kl
        changed.append(f"ppo_target_kl={args.ppo_target_kl}")

    if changed:
        print(
            f"[AutoTune] TD-aware training defaults applied for wireless_nodes={td_count}, "
            f"offered_load={offered_load:.2f}: " + ", ".join(changed)
        )

def run_episode(
    *,
    env: Env,
    scenario: Scenario,
    dag_templates: Sequence[Path],
    policy: Any,
    seed: int,
    task_arrival_prob: float,
    num_slots: int,
    time_step: Optional[float] = None,
    max_steps: int = 20000,
    train_policy: bool = True,

    service_seq_encoder: Optional["ServiceDependencySequenceEncoder"] = None,
    cache_policy: Optional[Any] = None,
    cache_train_freq: int = 200,
    cache_update_every: int = 1,
    app_ddl: float = 12.0,
    ddl_norm_ref: Optional[float] = None,
    energy_norm_ref: float = 0.01,
) -> Tuple[Dict, Dict, Dict[int, "nx.DiGraph"], Dict[int, Any]]:
    """按 time-slot 推进仿真：每个无线节点按概率生成一个 DAG 应用，然后并发卸载执行。

    返回：
    - filtered_task_info: 过滤掉 Start/Exit 的 task_info
    - summary: 简要统计(completed/failed/makespan)
    - slot_service_dependency_graphs: 时隙级服务依赖图(nx.DiGraph),边权重=频次
    - slot_service_state_by_slot: 若提供 service_seq_encoder，则每个时隙的状态编码（默认存为可序列化 list）
    """

    if not (0.0 <= float(task_arrival_prob) <= 1.0):
        raise ValueError("task_arrival_prob must be in [0, 1]")
    if num_slots <= 0:
        raise ValueError("num_slots must be positive")
    if cache_update_every <= 0:
        raise ValueError("cache_update_every must be positive")
    if app_ddl <= 0:
        raise ValueError("app_ddl must be positive")
    if energy_norm_ref <= 0:
        raise ValueError("energy_norm_ref must be positive")

    ddl_norm_ref = float(app_ddl if ddl_norm_ref is None else ddl_norm_ref)
    if ddl_norm_ref <= 0:
        raise ValueError("ddl_norm_ref must be positive")

    step = float(time_step if time_step is not None else getattr(env, "time_slot", 1.0))
    wireless_nodes = _pick_wireless_nodes(scenario)
    if not wireless_nodes:
        raise RuntimeError("No wireless nodes detected in scenario (flag_only_wireless=True)")
    if not dag_templates:
        raise ValueError("dag_templates cannot be empty")

    _log(f"\n{'='*80}")
    _log("DAG Task Offloading - Simulation Start")
    _log(f"{'='*80}")
    _log(f"Loaded {len(dag_templates)} DAGs")
    _log(f"Time slot duration: {step:.2f}s")
    _log(f"Simulating {num_slots} time slots")
    _log(f"Task arrival probability: {float(task_arrival_prob):.2f}")
    _log(f"{'='*80}\n")

    # RandomPolicy 使用的是模块级 random；这里固定 seed 以便可复现
    random.seed(int(seed))

    # 候选卸载目的节点（不含无线节点）；后续会基于任务服务进一步过滤
    base_action_nodes = _pick_action_nodes(scenario)

    use_ppo = isinstance(policy, dict) or (
        hasattr(policy, "select_action") and hasattr(policy, "store_transition") and hasattr(policy, "update")
    )
    policy_map: Dict[str, Any] = policy if isinstance(policy, dict) else {}
    if use_ppo and policy_map:
        for _agent_policy in policy_map.values():
            if hasattr(_agent_policy, "reset_episode"):
                _agent_policy.reset_episode()
    pending_ppo_by_agent: Dict[str, Dict[str, PendingPPORecord]] = {}
    task_agent_map: Dict[str, str] = {}

    _log(f"Wireless nodes: {wireless_nodes}")
    _log(f"Action nodes: {base_action_nodes}\n")

    rng = random.Random(int(seed))
    app_counter = 0

    active_apps: Dict[str, Dict] = {}
    all_apps_created = 0
    all_tasks_created = 0
    aborted_tasks = 0
    failed_apps = 0
    skipped_apps = 0

    dag_makespans: List[float] = []
    dag_makespan_by_app: Dict[str, float] = {}
    app_src_by_app: Dict[str, str] = {}
    dag_makespans_by_agent: Dict[str, List[float]] = {}

    # 时隙级服务依赖统计：slot_index -> {(service_u, service_v): count}
    slot_service_dependency_counts: Dict[int, Dict[Tuple[str, str], int]] = {}
    # 时隙级服务依赖图：slot_index -> nx.DiGraph
    slot_service_dependency_graphs: Dict[int, "nx.DiGraph"] = {}
    # 时隙级服务依赖图的状态编码：slot_index -> state (Tensor 或 list)
    slot_service_state_by_slot: Dict[int, Any] = {}

    # 缓存策略相关
    cache_train_freq = max(1, int(cache_train_freq))
    cache_update_every = max(1, int(cache_update_every))
    cache_nodes = [
        node
        for node in scenario.get_nodes().values()
        if not getattr(node, "flag_only_wireless", False)
        and not getattr(node, "is_cloud", False)
        and (node.service_cache_capacity or 0) > 0
    ]

    cache_rewards: List[float] = []
    cache_fetch_costs: List[float] = []
    episode_cache_hit_count_total = 0.0
    episode_cache_request_count_total = 0.0

    cache_node_name_set = {str(getattr(node, "name", "")) for node in cache_nodes}
    wireless_to_access_node = _build_wireless_to_access_node_map(scenario)
    wireless_to_cache_nodes = _build_wireless_to_cache_nodes(scenario, cache_nodes)
    cache_neighbor_map = _build_cache_neighbor_map(scenario, cache_nodes)
    max_cache_node_cpu_freq = max(
        [float(getattr(node, "max_cpu_freq", 0.0) or 0.0) for node in cache_nodes],
        default=1.0,
    )
    service_categories = list(getattr(cache_policy, "service_categories", [])) if cache_policy is not None else []
    service_sizes = dict(getattr(cache_policy, "service_sizes", {})) if cache_policy is not None else {}

    prev_cache_indicator = _snapshot_cache_indicator(cache_nodes, service_categories) if cache_policy is not None else {}
    curr_cache_indicator = dict(prev_cache_indicator)
    frame_request_counts: Dict[str, Dict[str, int]] = _init_frame_request_counter(cache_nodes)
    historical_request_counts: Dict[str, Dict[str, int]] = _init_frame_request_counter(cache_nodes)

    pending_cache_step_records: List[Tuple] = []
    pending_cache_global_record: Optional[Dict[str, object]] = None
    cache_frame_counter = 0

    def total_regular_tasks(app: Application) -> int:
        return len([k for k in app.tasks.keys() if not _is_special_task_id(str(k))])

    def completed_regular_tasks(app: Application) -> int:
        # 依赖 Task.deallocate -> Application.mark_task_completed 自动推进
        return len([tid for tid in app._completed if not _is_special_task_id(str(tid))])  # noqa: SLF001

    # 上限防止死循环（允许超过 horizon 一直运行到 max_steps）
    max_total_slots = int(max_steps)

    pbar = tqdm(total=0, desc="Completed tasks", unit="task")
    pbar_total_completed = 0

    total_slots = 0

    for slot_k in range(max_total_slots):

        if not active_apps and slot_k >= num_slots:
            break

        now = float(env.controller.now)

        # 收集当前时隙新生成的 DAG（用于构建时隙级服务依赖图）
        slot_created_apps: List[Application] = []

        # 1) 固定 horizon 内：每个无线节点按概率生成一个应用（从模板池随机抽取）
        if slot_k < num_slots:
            for wn in wireless_nodes:
                if rng.random() >= float(task_arrival_prob):
                    continue
                selected = rng.choice(list(dag_templates))
                app_id = f"app{app_counter}_slot{slot_k}_{wn}"
                app_counter += 1

                app = load_application_from_template(selected, application_id=app_id, src_name=wn)
                # Start 节点哨兵已在 load_application_from_template 里处理

                # 这里的 start_time 作为“生成时间”，用于 makespan=finish-start
                app.start_time = float(now)
                total_tasks = total_regular_tasks(app)

                if total_tasks <= 0:
                    skipped_apps += 1
                    all_apps_created += 1
                    _log(
                        f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                        f"DAG {app_id} skipped (no regular tasks)"
                    )
                else:
                    access_agent = str(wireless_to_access_node.get(str(wn), ""))
                    active_apps[app_id] = {
                        "app": app,
                        "submitted": set(),
                        "total_tasks": total_tasks,
                        "created_at": now,
                        "template": selected.name,
                        "src": wn,
                        "agent": access_agent,
                    }
                    app_src_by_app[str(app_id)] = str(wn)
                    slot_created_apps.append(app)
                    all_apps_created += 1
                    all_tasks_created += int(total_tasks)

        # 1.1) 构建本时隙的服务依赖图（边权重=频次）
        if slot_created_apps:
            slot_counts = build_service_dependency_counts_for_apps(slot_created_apps)
            if slot_counts:
                slot_service_dependency_counts[int(slot_k)] = slot_counts
                slot_service_dependency_graphs[int(slot_k)] = build_service_dependency_graph_for_apps(slot_created_apps)

        # 1.2)每个时隙：用过去 window_size 个时隙的服务依赖图做 GAT->LSTM 编码
        # 这里把“当前时隙新生成的 DAG”也纳入历史窗口（因为 slot_graphs 已写入）。
        if service_seq_encoder is not None:
            try:
                state = service_seq_encoder.encode_from_slot_dict(
                    slot_service_dependency_graphs,
                    end_slot_inclusive=int(slot_k),
                )
                try:
                    slot_service_state_by_slot[int(slot_k)] = state.detach().cpu().tolist()
                except Exception:
                    slot_service_state_by_slot[int(slot_k)] = state
            except Exception as e:
                slot_service_state_by_slot[int(slot_k)] = {"error": str(e)}

        # 1.3)每个时间框起点：基于 D3QN 的缓存决策
        cache_step_records: List[Tuple] = []
        cache_global_record: Optional[Dict[str, object]] = None
        if cache_policy is not None and cache_nodes and (slot_k % cache_update_every == 0):
            frame_request_counts = _init_frame_request_counter(cache_nodes)
            if hasattr(cache_policy, "set_request_context"):
                cache_policy.set_request_context(historical_request_counts, prev_cache_indicator)
            if hasattr(cache_policy, "update_cache"):
                cache_update_result = cache_policy.update_cache(
                    frame_idx=int(slot_k // cache_update_every),
                    system_state={
                        "cache_nodes": cache_nodes,
                        "ready_tasks_by_node": _collect_ready_tasks_for_cache(active_apps, wireless_to_access_node),
                        "neighbor_map": cache_neighbor_map,
                        "now": now,
                        "app_ddl": float(app_ddl),
                        "max_node_cpu_freq": float(max_cache_node_cpu_freq),
                    },
                )
                for node, action_vec in cache_update_result.get("actions", []):
                    cache_policy.apply_action(node, action_vec)
                pending_cache_global_record = None
                pending_cache_step_records = []
            elif hasattr(cache_policy, "select_actions_global"):
                cache_global_record = cache_policy.select_actions_global(cache_nodes)
                for node, action_vec in zip(cache_global_record.get("nodes", []), cache_global_record.get("actions", [])):
                    cache_policy.apply_action(node, action_vec)
                pending_cache_global_record = cache_global_record
                pending_cache_step_records = []
            else:
                cache_step_records = cache_policy.select_actions(cache_nodes)
                for node, _state_vec, _lstm_hist, action_vec in cache_step_records:
                    cache_policy.apply_action(node, action_vec)
                pending_cache_step_records = list(cache_step_records)
                pending_cache_global_record = None
            curr_cache_indicator = _snapshot_cache_indicator(cache_nodes, service_categories)

        # 2) 为所有活跃应用释放就绪任务并卸载（同一 agent 内批量决策）
        failed_app_ids: Set[str] = set()
        ready_tasks_by_app: Dict[str, List[Task]] = {}
        task_candidates: Dict[str, List[str]] = {}
        task_ingress_agent: Dict[str, str] = {}

        for app_id, record in list(active_apps.items()):
            app: Application = record["app"]
            submitted: Set = record["submitted"]
            ready_tasks = app.get_ready_tasks(exclude=submitted, include_special=False)
            if not ready_tasks:
                continue
            ready_tasks_by_app[app_id] = []
            for task in ready_tasks:
                wireless_name = str(getattr(task, "src_name", None) or record.get("src") or "")
                ingress_agent = str(wireless_to_access_node.get(wireless_name, record.get("agent") or ""))
                if not ingress_agent:
                    _log(
                        f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                        f"DAG {app_id} failed (wireless node {wireless_name} has no access ES)"
                    )
                    failed_app_ids.add(app_id)
                    ready_tasks_by_app.pop(app_id, None)
                    break
                eligible_nodes = _eligible_action_nodes_for_task(
                    scenario,
                    task=task,
                    candidate_nodes=base_action_nodes,
                )
                if not eligible_nodes:
                    _log(
                        f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                        f"DAG {app_id} failed (no eligible nodes for service "
                        f"'{task.get_service_category()}')"
                    )
                    failed_app_ids.add(app_id)
                    ready_tasks_by_app.pop(app_id, None)
                    break
                ready_tasks_by_app[app_id].append(task)
                task_candidates[str(task.id)] = list(eligible_nodes)
                task_ingress_agent[str(task.id)] = ingress_agent

        # 2.1) 批量决策：同一 agent 在一个时隙对所有就绪任务一起推理
        task_action_records: Dict[str, Tuple[int, Dict[str, object], float, float, List[int], str, str]] = {}
        if use_ppo:
            tasks_by_agent: Dict[str, List[Task]] = {}
            candidates_by_agent: Dict[str, List[List[str]]] = {}
            for app_id, tasks in ready_tasks_by_app.items():
                if app_id in failed_app_ids:
                    continue
                for task in tasks:
                    agent_key = str(task_ingress_agent.get(str(task.id), ""))
                    if not agent_key:
                        continue
                    tasks_by_agent.setdefault(agent_key, []).append(task)
                    candidates_by_agent.setdefault(agent_key, []).append(task_candidates[str(task.id)])

            for agent_key, tasks in tasks_by_agent.items():
                agent_policy = policy_map.get(str(agent_key)) if policy_map else policy
                if agent_policy is None:
                    continue
                candidates_list = candidates_by_agent.get(agent_key, [])
                if hasattr(agent_policy, "select_actions"):
                    decisions = agent_policy.select_actions(tasks, candidates_list)
                else:
                    decisions = [agent_policy.select_action(t, candidates=c) for t, c in zip(tasks, candidates_list)]
                for task, decision in zip(tasks, decisions):
                    action, obs, logp, value, mask = decision
                    dst_name = agent_policy.action_to_node_name(action)
                    task_action_records[str(task.id)] = (
                        int(action),
                        obs,
                        float(logp),
                        float(value),
                        list(mask),
                        dst_name,
                        str(agent_key),
                    )

        # 2.2) 按应用顺序提交任务（保持原有失败语义）
        for app_id, record in list(active_apps.items()):
            if app_id in failed_app_ids:
                continue
            app: Application = record["app"]
            submitted: Set = record["submitted"]
            ready_tasks = ready_tasks_by_app.get(app_id, [])
            for task in ready_tasks:
                submitted.add(task.application_node_id if task.application_node_id is not None else task.id)
                if use_ppo:
                    action_record = task_action_records.get(str(task.id))
                    if action_record is None:
                        continue
                    action, obs, logp, value, mask, dst_name, agent_key = action_record
                    pending_ppo_by_agent.setdefault(str(agent_key), {})[str(task.id)] = PendingPPORecord(
                        obs=obs,
                        action=int(action),
                        logp=float(logp),
                        value=float(value),
                        mask=list(mask),
                    )
                    task_agent_map[str(task.id)] = str(agent_key)
                else:
                    eligible_nodes = task_candidates.get(str(task.id), [])
                    dst_name = policy.act(task, candidates=eligible_nodes)
                try:
                    env.process(task=task, dst_name=dst_name)
                except Exception as exc:  # noqa: BLE001
                    _log(
                        f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                        f"DAG {app_id} failed during env.process ({exc})"
                    )
                    if use_ppo:
                        agent_key = task_agent_map.get(str(task.id))
                        if agent_key is not None and agent_key in policy_map:
                            pending = pending_ppo_by_agent.get(agent_key, {}).pop(str(task.id), None)
                            if pending is not None:
                                policy_map[agent_key].store_transition(
                                    obs=pending.obs,
                                    action=pending.action,
                                    logp=pending.logp,
                                    value=pending.value,
                                    reward=-1e3,
                                    mask=pending.mask,
                                )
                    failed_app_ids.add(app_id)
                    break

                # 记录时间框内的服务请求次数 Ψ_m^k(ℓ)
                if cache_policy is not None and cache_nodes:
                    service_name = _task_service(task)
                    if service_name and not _is_start_or_exit_service(service_name):
                        src_td = str(getattr(task, "src_name", None) or record.get("src") or "")
                        associated_nodes = wireless_to_cache_nodes.get(src_td, [])
                        if not associated_nodes and str(dst_name) in cache_node_name_set:
                            associated_nodes = [str(dst_name)]
                        for es_name in associated_nodes:
                            per_node = frame_request_counts.setdefault(str(es_name), {})
                            per_node[service_name] = int(per_node.get(service_name, 0)) + 1
                _log(
                    f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                    f"Task {task.id} -> {dst_name}"
                )

        if failed_app_ids:
            for app_id in failed_app_ids:
                record = active_apps.pop(app_id, None)
                if record is None:
                    continue
                app: Application = record["app"]
                remaining = max(0, int(record["total_tasks"]) - completed_regular_tasks(app))
                aborted_tasks += remaining
                failed_apps += 1
                _log(
                    f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                    f"DAG {app_id} removed (aborted_tasks+={remaining})"
                )

        # 3) 推进仿真一个 slot
        env.run(until=env.controller.now + step)

        # 3.1) PPO: 收集已完成任务奖励
        if use_ppo and pending_ppo_by_agent:
            for task_id, agent_key in list(task_agent_map.items()):
                if task_id not in env.logger.task_info:
                    continue
                if agent_key not in policy_map:
                    task_agent_map.pop(task_id, None)
                    continue
                pending = pending_ppo_by_agent.get(agent_key, {}).pop(task_id, None)
                if pending is None:
                    continue
                reward = _reward_from_task_info(
                    env.logger.task_info[task_id],
                    env.logger.task_energy_info.get(task_id, []),
                    ddl_ref=float(ddl_norm_ref),
                    energy_ref=float(energy_norm_ref),
                )
                policy_map[agent_key].store_transition(
                    obs=pending.obs,
                    action=pending.action,
                    logp=pending.logp,
                    value=pending.value,
                    reward=reward,
                    mask=pending.mask,
                )
                task_agent_map.pop(task_id, None)

        # 4) 回收已完成应用
        finished_ids = []
        slot_completed_delta = 0
        for app_id, record in list(active_apps.items()):
            app: Application = record["app"]
            completed = completed_regular_tasks(app)
            total = int(record["total_tasks"])
            if 0 < total <= completed:
                finished_ids.append(app_id)

        slot_finished_makespans: List[float] = []
        for app_id in finished_ids:
            record = active_apps.pop(app_id)
            app: Application = record["app"]

            # DAG makespan：finish_time - start_time（start_time 在创建时刻设置）
            if app.finish_time >= 0 and app.start_time >= 0:
                makespan = float(app.finish_time - app.start_time)
                dag_makespans.append(makespan)
                dag_makespan_by_app[app_id] = makespan
                slot_finished_makespans.append(makespan)
                agent_key = str(record.get("agent") or wireless_to_access_node.get(str(record.get("src")), ""))
                dag_makespans_by_agent.setdefault(agent_key, []).append(makespan)
            _log(
                f"[{env.controller.now:7.2f}] Slot {slot_k}: "
                f"DAG {app_id} completed (template={record['template']}, src={record['src']})"
            )

        # 5) 更新进度（基于 env.logger.task_info，而不是 app 统计，避免重复计数）
        filtered_task_info = _filter_task_info(env.logger.task_info, exclude_special=True)
        total_completed_now = sum(1 for _, v in filtered_task_info.items() if v[0] == 0)
        total_failed_now = sum(1 for _, v in filtered_task_info.items() if v[0] != 0)
        if total_completed_now > pbar_total_completed:
            slot_completed_delta = total_completed_now - pbar_total_completed
            pbar_total_completed = total_completed_now
            pbar.total = max(pbar.total or 0, all_tasks_created)
            pbar.update(slot_completed_delta)

        # 5.1)（可选）缓存策略：按时间框结算奖励并训练
        terminal_ready = bool(not active_apps and (total_completed_now + total_failed_now + aborted_tasks) >= int(all_tasks_created))
        frame_end = bool((slot_k + 1) % cache_update_every == 0) or terminal_ready
        if cache_policy is not None and cache_nodes and frame_end:
            reward_by_node: Dict[str, float] = {}
            reward_vec_by_node: Dict[str, np.ndarray] = {}
            frame_hit_ratio_sum = 0.0
            frame_fetch_cost_sum = 0.0
            frame_hit_count_total = 0.0
            frame_req_count_total = 0.0
            svc_index = {str(s): i for i, s in enumerate(service_categories)}

            for node in cache_nodes:
                node_name = str(getattr(node, "name", ""))
                req_counter = frame_request_counts.get(node_name, {})
                total_req = float(sum(req_counter.values()))
                hit_vec = np.zeros(len(service_categories), dtype=np.float32)
                fetch_cost_vec = np.zeros(len(service_categories), dtype=np.float32)

                hit_count = 0.0
                for svc, cnt in req_counter.items():
                    y_mk = float(curr_cache_indicator.get(node_name, {}).get(str(svc), 0))
                    svc_key = str(svc)
                    cnt_val = float(cnt)
                    per_svc_hit = y_mk * cnt_val
                    hit_count += per_svc_hit
                    idx = svc_index.get(svc_key)
                    if idx is not None:
                        hit_vec[idx] += float(per_svc_hit)
                hit_ratio = (hit_count / total_req) if total_req > 0 else 0.0

                fetch_cost = 0.0
                r_c = GlobalParameter.Cloud_LinkBandwidth
                for svc in service_categories:
                    y_prev = int(prev_cache_indicator.get(node_name, {}).get(str(svc), 0))
                    y_curr = int(curr_cache_indicator.get(node_name, {}).get(str(svc), 0))
                    if (y_curr - y_prev) == 1:
                        w_k = float(service_sizes.get(str(svc), 0.0)) * 8 * 1024 * 1024  # MB -> bits
                        svc_fetch = (w_k / r_c)
                        fetch_cost += svc_fetch
                        idx = svc_index.get(str(svc))
                        if idx is not None:
                            fetch_cost_vec[idx] += float(svc_fetch)

                if total_req > 0:
                    reward_vec = hit_vec / float(total_req)
                else:
                    reward_vec = np.zeros(len(service_categories), dtype=np.float32)
                reward_vec = reward_vec - fetch_cost_vec

                reward_m = float(np.sum(reward_vec))
                reward_by_node[node_name] = reward_m
                reward_vec_by_node[node_name] = reward_vec.astype(np.float32)
                frame_hit_ratio_sum += float(hit_ratio)
                frame_fetch_cost_sum += float(fetch_cost)
                frame_hit_count_total += float(hit_count)
                frame_req_count_total += float(total_req)

            # 集中式：全局奖励为 sum_m r_m；分布式：每个节点使用各自 r_m
            reward_global = float(sum(reward_by_node.values()))
            cache_rewards.append(float(reward_global))
            cache_fetch_costs.append(float(frame_fetch_cost_sum))
            episode_cache_hit_count_total += float(frame_hit_count_total)
            episode_cache_request_count_total += float(frame_req_count_total)

            done_flag = bool(slot_k >= num_slots and not active_apps)
            if pending_cache_global_record is not None:
                next_global_state = cache_policy.build_global_state(cache_nodes)
                cache_policy.update_global_history(next_global_state)
                next_global_lstm = cache_policy._get_global_history()
                cache_policy.store_transition_global(
                    state=pending_cache_global_record["state"],
                    lstm_state=pending_cache_global_record["lstm_state"],
                    action=np.stack(pending_cache_global_record["actions"], axis=0),
                    reward=np.stack(
                        [
                            reward_vec_by_node.get(
                                str(getattr(node, "name", "")),
                                np.zeros(len(service_categories), dtype=np.float32),
                            )
                            for node in pending_cache_global_record.get("nodes", [])
                        ],
                        axis=0,
                    ),
                    next_state=next_global_state,
                    next_lstm_state=next_global_lstm,
                    done=done_flag,
                )
                cache_frame_counter += 1
                if cache_frame_counter > 0 and (cache_frame_counter % cache_train_freq == 0):
                    cache_policy.learn_global()
            elif pending_cache_step_records:
                for node, state_vec, lstm_hist, action_vec in pending_cache_step_records:
                    next_state_vec = cache_policy.build_state(node)
                    cache_policy.update_history(node.name, next_state_vec)
                    next_lstm = cache_policy._get_history(node.name)
                    node_reward = reward_vec_by_node.get(
                        str(node.name),
                        np.zeros(len(service_categories), dtype=np.float32),
                    )
                    cache_policy.store_transition(
                        state=state_vec,
                        lstm_state=lstm_hist,
                        action=action_vec,
                        reward=node_reward,
                        next_state=next_state_vec,
                        next_lstm_state=next_lstm,
                        done=done_flag,
                    )
                cache_frame_counter += 1
                if cache_frame_counter > 0 and (cache_frame_counter % cache_train_freq == 0):
                    cache_policy.learn()

            historical_request_counts = {
                str(node_name): {str(svc): int(cnt) for svc, cnt in dict(per_node).items()}
                for node_name, per_node in frame_request_counts.items()
            }

            prev_cache_indicator = curr_cache_indicator
        # 没有活跃应用且已全部结算时立即结束
        if not active_apps and (total_completed_now + total_failed_now + aborted_tasks) >= int(all_tasks_created):
            break

        total_slots += 1

    pbar.close()

    if use_ppo:
        for agent_key, pending_map in list(pending_ppo_by_agent.items()):
            if agent_key not in policy_map:
                pending_map.clear()
                continue
            for task_id, pending in list(pending_map.items()):
                if task_id in env.logger.task_info:
                    reward = _reward_from_task_info(
                        env.logger.task_info[task_id],
                        env.logger.task_energy_info.get(task_id, []),
                        ddl_ref=float(app_ddl),
                        energy_ref=float(energy_norm_ref),
                    )
                else:
                    reward = -1e3
                policy_map[agent_key].store_transition(
                    obs=pending.obs,
                    action=pending.action,
                    logp=pending.logp,
                    value=pending.value,
                    reward=reward,
                    mask=pending.mask,
                )
            pending_map.clear()
        pending_ppo_by_agent.clear()
        task_agent_map.clear()

        for agent_key, agent_policy in policy_map.items():
            agent_makespans = dag_makespans_by_agent.get(agent_key, [])
            terminal_reward = float("nan")
            if agent_makespans:
                terminal_reward = -float(sum(agent_makespans) / len(agent_makespans))
            if not math.isfinite(terminal_reward):
                terminal_reward = 0.0
            agent_policy.finish_episode(terminal_reward)
            if train_policy:
                agent_policy.update()

    filtered = _filter_task_info(env.logger.task_info, exclude_special=True)
    completed = sum(1 for _, v in filtered.items() if v[0] == 0)
    failed = sum(1 for _, v in filtered.items() if v[0] != 0)

    # episode 级应用能耗统计（基于 env.logger.task_energy_info 聚合）
    app_total_energy_by_app: Dict[str, float] = {}
    app_exe_energy_by_app: Dict[str, float] = {}
    app_trans_energy_by_app: Dict[str, float] = {}
    task_energy_info = getattr(env.logger, "task_energy_info", {}) or {}
    for task_id, energy_tuple in task_energy_info.items():
        if _is_special_task_id(task_id):
            continue
        app_id = _application_id_from_task_id(str(task_id))
        if not app_id:
            continue
        try:
            exe_energy = float(energy_tuple[0])
            trans_energy = float(energy_tuple[1])
        except Exception:
            continue
        total_energy = exe_energy + trans_energy
        app_total_energy_by_app[app_id] = app_total_energy_by_app.get(app_id, 0.0) + total_energy
        app_exe_energy_by_app[app_id] = app_exe_energy_by_app.get(app_id, 0.0) + exe_energy
        app_trans_energy_by_app[app_id] = app_trans_energy_by_app.get(app_id, 0.0) + trans_energy

    app_energy_total = float(sum(app_total_energy_by_app.values()))
    app_exe_energy_total = float(sum(app_exe_energy_by_app.values()))
    app_trans_energy_total = float(sum(app_trans_energy_by_app.values()))
    app_energy_avg = (app_energy_total / float(all_apps_created)) if all_apps_created > 0 else float("nan")
    app_exe_energy_avg = (app_exe_energy_total / float(all_apps_created)) if all_apps_created > 0 else float("nan")
    app_trans_energy_avg = (app_trans_energy_total / float(all_apps_created)) if all_apps_created > 0 else float("nan")
    dag_makespans_avg = float(sum(dag_makespans) / len(dag_makespans)) if dag_makespans else float("nan")
    dag_makespans_min = float(min(dag_makespans)) if dag_makespans else float("nan")
    dag_makespans_max = float(max(dag_makespans)) if dag_makespans else float("nan")
    apps_within_ddl = int(sum(1 for v in dag_makespan_by_app.values() if float(v) <= float(app_ddl)))
    app_success_rate = (apps_within_ddl / float(all_apps_created)) if all_apps_created > 0 else float("nan")
    weighted_norm_latency_energy_app, latency_norm_app, energy_norm_app = _normalized_weighted_latency_energy(
        avg_makespan=dag_makespans_avg,
        avg_energy=app_energy_avg,
        ddl_ref=float(ddl_norm_ref),
        energy_ref=float(energy_norm_ref),
    )
    total_td_count = int(len(wireless_nodes))
    td_weighted_sum_by_td: Dict[str, float] = {str(td): 0.0 for td in wireless_nodes}
    td_latency_norm_sum_by_td: Dict[str, float] = {str(td): 0.0 for td in wireless_nodes}
    td_energy_norm_sum_by_td: Dict[str, float] = {str(td): 0.0 for td in wireless_nodes}
    td_has_valid_term: Dict[str, bool] = {str(td): False for td in wireless_nodes}

    for app_id, makespan in dag_makespan_by_app.items():
        td_name = str(app_src_by_app.get(str(app_id), ""))
        if not td_name:
            continue
        app_energy = float(app_total_energy_by_app.get(str(app_id), 0.0))
        app_weighted, app_latency_norm, app_energy_norm = _normalized_weighted_latency_energy(
            avg_makespan=float(makespan),
            avg_energy=app_energy,
            ddl_ref=float(ddl_norm_ref),
            energy_ref=float(energy_norm_ref),
        )
        if not (math.isfinite(app_weighted) and math.isfinite(app_latency_norm) and math.isfinite(app_energy_norm)):
            continue
        td_weighted_sum_by_td[td_name] = td_weighted_sum_by_td.get(td_name, 0.0) + float(app_weighted)
        td_latency_norm_sum_by_td[td_name] = td_latency_norm_sum_by_td.get(td_name, 0.0) + float(app_latency_norm)
        td_energy_norm_sum_by_td[td_name] = td_energy_norm_sum_by_td.get(td_name, 0.0) + float(app_energy_norm)
        td_has_valid_term[td_name] = True

    active_td_count = int(sum(1 for _, has_term in td_has_valid_term.items() if has_term))
    weighted_norm_latency_energy = (
        float(sum(td_weighted_sum_by_td.values()) / float(total_td_count)) if total_td_count > 0 else float("nan")
    )
    latency_norm = (
        float(sum(td_latency_norm_sum_by_td.values()) / float(total_td_count)) if total_td_count > 0 else float("nan")
    )
    energy_norm = (
        float(sum(td_energy_norm_sum_by_td.values()) / float(total_td_count)) if total_td_count > 0 else float("nan")
    )
    tasks_by_node: Dict[str, int] = {}
    for _task_id, info in filtered.items():
        # info: (status, [times], (src_name, dst_name))
        try:
            _dst_name = info[2][1]
        except Exception:
            continue
        tasks_by_node[str(_dst_name)] = tasks_by_node.get(str(_dst_name), 0) + 1
    summary = {
        "num_slots": int(total_slots),
        "task_arrival_prob": float(task_arrival_prob),
        "apps_created": int(all_apps_created),
        "tasks_created": int(all_tasks_created),
        "skipped_apps": int(skipped_apps),
        "aborted_tasks": int(aborted_tasks),
        "failed_apps": int(failed_apps),
        "completed": int(completed),
        "failed": int(failed),
        "simulation_now": float(env.controller.now),
        "dag_makespan_count": int(len(dag_makespans)),
        "dag_makespan_avg": dag_makespans_avg,
        "dag_makespan_min": dag_makespans_min,
        "dag_makespan_max": dag_makespans_max,
        "app_ddl": float(app_ddl),
        "energy_norm_ref": float(energy_norm_ref),
        "apps_within_ddl": int(apps_within_ddl),
        "app_success_rate": float(app_success_rate),
        # 如需逐应用明细，可在此字典中查看
        "dag_makespan_by_app": dag_makespan_by_app,
        # 时隙级服务依赖图（边权重=该依赖在本时隙新生成 DAG 中出现的次数）
        # 为保证可 JSON 序列化，这里将 (u,v) tuple 转为 "u->v" 字符串。
        "slot_service_dependency": {
            int(slot): {f"{u}->{v}": int(cnt) for (u, v), cnt in edges.items()}
            for slot, edges in slot_service_dependency_counts.items()
        },
        "service_state_window_size": int(service_seq_encoder.window_size) if service_seq_encoder is not None else None,
        "cache_train_freq": int(cache_train_freq) if cache_policy is not None else None,
        "cache_update_every": int(cache_update_every) if cache_policy is not None else None,
        "cache_reward_total": float(sum(cache_rewards)) if cache_rewards else 0.0,
        "cache_reward_avg": float(sum(cache_rewards) / len(cache_rewards)) if cache_rewards else float("nan"),
        "cache_hit_rate_avg": (
            float(episode_cache_hit_count_total / episode_cache_request_count_total)
            if episode_cache_request_count_total > 0
            else 0.0
        ),
        "cache_fetch_cost_avg": float(sum(cache_fetch_costs) / len(cache_fetch_costs)) if cache_fetch_costs else float("nan"),
        "app_energy_total": app_energy_total,
        "app_energy_avg": float(app_energy_avg),
        "app_exe_energy_avg": float(app_exe_energy_avg),
        "app_trans_energy_avg": float(app_trans_energy_avg),
        "tasks_by_node": tasks_by_node,
        "td_count": int(total_td_count),
        "active_td_count": int(active_td_count),
        "latency_norm_by_app": float(latency_norm_app),
        "energy_norm_by_app": float(energy_norm_app),
        "Weighted_MakeSpan_Energy_by_app": float(weighted_norm_latency_energy_app),
        "latency_norm": float(latency_norm),
        "energy_norm": float(energy_norm),
        "Weighted_MakeSpan_Energy": float(weighted_norm_latency_energy_app),
        "Weighted_MakeSpan_Energy_TD": float(weighted_norm_latency_energy),
    }
    return filtered, summary, slot_service_dependency_graphs, slot_service_state_by_slot


def _normalize_compute_allocation_mode(mode: str) -> str:
    normalized = str(mode).strip().lower()
    if normalized == "crao":
        normalized = "kkt"
    if normalized not in {"equal", "kkt"}:
        raise ValueError(f"Unsupported compute allocation mode: {mode}")
    return normalized


def create_env(
    scenario: Scenario,
    *,
    enable_logging: bool = False,
    compute_allocation_mode: str = "kkt",
    event_cpu_reuse_factor: float = 1.0,
) -> Env:
    env_config = PROJECT_ROOT / "core" / "configs" / "env_config_null.json"
    env = Env(scenario, config_file=str(env_config), enable_logging=enable_logging)
    env.compute_allocation_mode = _normalize_compute_allocation_mode(compute_allocation_mode)
    env.event_driven_cpu_reuse_factor = max(0.0, min(1.0, float(event_cpu_reuse_factor)))
    return env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DAG offloading demo (random policy)")
    parser.add_argument("--nodes", type=int, default=8, help="节点数量")
    parser.add_argument("--wireless-nodes", type=int, default=20, help="无线节点数量")
    parser.add_argument("--scenario-config", type=str, default=str(PROJECT_ROOT / "examples" / "scenarios" / "configs" / "config_Node8_WirelessNode35_overlap.json"), help="Scenario JSON 配置路径",)
    parser.add_argument("--episodes", type=int, default=300, help="训练episode")
    parser.add_argument(
        "--dag-template-dir",
        type=str,
        default=str(
            PROJECT_ROOT
            / "examples"
            / "artifacts"
            / "layered_dag_demo"
            / "width_1.0"
        ),
        help="DAG JSON 模板池目录（*.json)",
    )
    parser.add_argument("--seed", type=int, default=32, help="随机种子(DAG生成 + 随机卸载）")
    parser.add_argument("--num-slots", type=int, default=50, help="time-slot 数（固定 horizon)")
    parser.add_argument("--task-arrival-prob", type=float, default=0.7, help="每个 time-slot 内每个无线节点生成一个应用的概率 (0~1)",)
    parser.add_argument("--max-steps", type=int, default=20000, help="仿真最大步数（防止死循环）")
    parser.add_argument("--time-step", type=float, default=0.5, help="每步推进的仿真时长（默认 env.time_slot)")
    parser.add_argument(
        "--compute-allocation-mode",
        type=str,
        choices=["equal", "kkt", "crao"],
        default="kkt",
        help="计算资源分配策略：equal(均分) | kkt/crao(求解器)",
    )
    parser.add_argument("--app-ddl", type=float, default=12.0, help="application 时延要求 DDL（秒），用于统计按时完成数与完成率")
    parser.add_argument("--energy-norm-ref", type=float, default=0.01, help="能耗归一化基准（J），用于加权指标中的能耗归一化")
    parser.add_argument(
        "--event-cpu-reuse-factor",
        type=float,
        default=1,
        help="事件驱动 CPU 重平衡时可复用的剩余 CPU 比例，范围 [0, 1]",
    )

    # Cache policy
    parser.add_argument(
        "--cache-policy",
        type=str,
        choices=["d3qn", "cachof"],
        default="cachof",
        help="缓存策略：d3qn(原始学习式缓存) | cachof(CachOf 风格启发式基线)",
    )
    parser.add_argument("--cache-train-freq", type=int, default=2, help="缓存策略训练频率 N（每 N 个时间框更新一次）")
    parser.add_argument("--cache-update-every", type=int, default=5, help="缓存时间框长度 N（每 N 个时隙选择/应用一次缓存动作）")
    parser.add_argument("--cache-alpha", type=float, default=0.3, help="CachOf: 历史热度与当前需求的融合权重 alpha")
    parser.add_argument("--cache-rho", type=float, default=0.5, help="CachOf: 历史热度 EMA 系数 rho")
    parser.add_argument("--cache-beta", type=float, default=0.6, help="CachOf: 邻居缓存冗余惩罚系数 beta")
    parser.add_argument(
        "--cache-priority-mode",
        type=str,
        choices=["uniform", "existing_priority", "slack", "critical_path"],
        default="slack",
        help="CachOf: 当前帧需求权重模式",
    )
    parser.add_argument(
        "--cache-knapsack-mode",
        type=str,
        choices=["auto", "dp", "greedy"],
        default="greedy",
        help="CachOf: 背包求解模式",
    )
    parser.add_argument(
        "--disable-cache-collaboration",
        action="store_true",
        help="CachOf: 禁用邻居协同惩罚，退化为纯局部动态缓存",
    )
    parser.add_argument("--cache-normalize-history", action="store_true", help="CachOf: 对历史热度按节点归一化")
    parser.add_argument("--cache-normalize-demand", action="store_true", help="CachOf: 对当前需求按节点归一化")
    parser.add_argument("--cache-normalize-utility", action="store_true", help="CachOf: 对融合效用按节点归一化")
    parser.add_argument("--cache-verbose", action="store_true", help="输出 CachOf 缓存调试日志")

    # Optional: automatically load a pretrained ServiceDependencyGATEncoder and encode slot graphs.
    parser.add_argument("--pretrained-service-gat", type=str, default=str(PROJECT_ROOT / "examples" / "Model" / "service_dependency_gat_encoder.pt"), help="预训练服务依赖 GAT encoder checkpoint 路径（若存在会自动加载；失败会跳过）",)
    parser.add_argument("--encode-service-graphs", action="store_true", help="对时隙级服务依赖图做 GAT->LSTM 编码（需要 torch + torch_geometric)",)
    parser.add_argument("--window-size", type=int, default=5, help="服务依赖图序列窗口 W")
    parser.add_argument("--D3QN-lr", type=float, default=1e-4, help="D3QN learning rate")
    parser.add_argument("--device", type=str, default=None, help="torch device,例如 cpu / cuda:0")
    parser.add_argument("--ppo-lr", type=float, default=1e-4, help="PPO learning rate")
    parser.add_argument("--ppo-clip", type=float, default=0.01, help="PPO clip ratio")
    parser.add_argument("--ppo-ent", type=float, default=0.02, help="PPO entropy coef")
    parser.add_argument("--ppo-task-embed-dim", type=int, default=None, help="GAT task embedding dim (None=auto)")
    parser.add_argument("--ppo-model-dim", type=int, default=64, help="Transformer model dim")
    parser.add_argument("--ppo-num-heads", type=int, default=4, help="Transformer attention heads")
    parser.add_argument("--ppo-num-layers", type=int, default=1, help="Transformer layers")
    parser.add_argument("--ppo-dropout", type=float, default=0.1, help="Transformer dropout")
    parser.add_argument("--ppo-max-tasks-per-slot", type=int, default=128, help="Max ready tasks per slot (padding)")
    parser.add_argument("--ppo-batch-size", type=int, default=64, help="PPO update batch size")
    parser.add_argument("--ppo-update-epochs", type=int, default=1, help="PPO update epochs per episode")
    parser.add_argument("--ppo-min-update-size", type=int, default=64, help="Min transitions before PPO update")
    parser.add_argument("--ppo-max-update-samples", type=int, default=64, help="Cap samples per PPO update")
    parser.add_argument("--ppo-max-grad-norm", type=float, default=0.01, help="PPO max grad norm for gradient clipping")
    parser.add_argument("--ppo-target-kl", type=float, default=0.001, help="Target KL for PPO early stopping")
    parser.add_argument(
        "--ppo-action-mode",
        type=str,
        choices=["sample", "greedy"],
        default="greedy",
        help="PPO 动作选择模式：sample(训练推荐，按策略分布采样) | greedy(确定性 argmax)",
    )
    parser.add_argument("--ppo_update_every", type=int, default=10, help="Update PPO every N episodes")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _apply_td_scaling_defaults(args)
    compute_mode = _normalize_compute_allocation_mode(args.compute_allocation_mode)

    random.seed(int(args.seed))
    try:
        import numpy as np

        np.random.seed(int(args.seed))
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(int(args.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.seed))
    except Exception:
        pass

    # ---- device selection (safe) ----
    if args.device is None:
        # 自动选择：优先 GPU，否则 CPU
        if torch.cuda.is_available():
            args.device = torch.device("cuda:0")
        else:
            args.device = torch.device("cpu")
    else:
        # 用户显式指定 --device
        args.device = torch.device(args.device)

    print(f"[PPO] device={args.device} (cuda_available={torch.cuda.is_available()}, torch={torch.__version__})")
    print(f"[Env] ComputeAllocationMode={compute_mode}")
    print(f"[PPO] action_mode={args.ppo_action_mode}")
    print(
        "[PPO] train_cfg="
        f"max_tasks={args.ppo_max_tasks_per_slot}, batch={args.ppo_batch_size}, "
        f"min_update={args.ppo_min_update_size}, max_samples={args.ppo_max_update_samples}, "
        f"epochs={args.ppo_update_epochs}, clip={args.ppo_clip}, ent={args.ppo_ent}, "
        f"grad_norm={args.ppo_max_grad_norm}, target_kl={args.ppo_target_kl}"
    )
    print(
        "[Cache] cfg="
        f"policy={args.cache_policy}, update_every={args.cache_update_every}, beta={args.cache_beta}"
    )

    scenario_config_path = str(PROJECT_ROOT / "examples" / "scenarios" / "configs" / f"config_Node{args.nodes}_WirelessNode{args.wireless_nodes}_overlap.json")
    scenario = Scenario(config_file=scenario_config_path)
    src_name = _pick_src_node_name(scenario)
    export_metadata = _build_export_metadata(scenario, app_ddl=float(args.app_ddl))
    print(f"Scenario loaded from {scenario_config_path}")
    print(f"[Scenario] {_format_export_metadata(export_metadata)}")

    _log(f"Scenario config: {args.scenario_config}")
    _log(f"Task src node  : {src_name}")
    _log(f"Action nodes   : {_pick_action_nodes(scenario)}")

    dag_template_dir = Path(args.dag_template_dir)
    dag_templates = load_dag_template_pool(dag_template_dir)
    _log(f"DAG templates : {dag_template_dir} (count={len(dag_templates)})")

    episode_summaries: List[Dict[str, object]] = []

    node_order = _pick_action_nodes(scenario)
    compute_agent_nodes = list(node_order)
    cache_nodes = [
        node
        for node in scenario.get_nodes().values()
        if not getattr(node, "flag_only_wireless", False)
        and not getattr(node, "is_cloud", False)
        and (node.service_cache_capacity or 0) > 0
    ]
    cache_neighbor_map = _build_cache_neighbor_map(scenario, cache_nodes)
    policies_by_agent: Dict[str, TianshouPPOOffloadingPolicy] = {}
    ppo_deterministic = str(args.ppo_action_mode).strip().lower() == "greedy"
    for agent_name in compute_agent_nodes:
        policies_by_agent[str(agent_name)] = TianshouPPOOffloadingPolicy(
            scenario=scenario,
            node_order=node_order,
            task_embedding_dim=args.ppo_task_embed_dim,
            model_dim=int(args.ppo_model_dim),
            num_heads=int(args.ppo_num_heads),
            num_layers=int(args.ppo_num_layers),
            dropout=float(args.ppo_dropout),
            max_tasks_per_slot=int(args.ppo_max_tasks_per_slot),
            lr=float(args.ppo_lr),
            clip_ratio=float(args.ppo_clip),
            ent_coef=float(args.ppo_ent),
            update_epochs=int(args.ppo_update_epochs),
            batch_size=int(args.ppo_batch_size),
            min_update_size=int(args.ppo_min_update_size),
            max_update_samples=int(args.ppo_max_update_samples),
            max_grad_norm=float(args.ppo_max_grad_norm),
            target_kl=float(args.ppo_target_kl),
            deterministic=ppo_deterministic,
            device=args.device,
        )

    cache_policy_name = str(args.cache_policy).strip().lower()
    if cache_policy_name == "d3qn":
        cache_policy = D3QNCachePolicy(
            n_lstm_step=int(args.window_size),
            batch_size=64,
            memory_size=5000,
            lr=float(args.D3QN_lr),
            centralized=True,
            num_nodes=len(cache_nodes),
        )
    else:
        cache_policy = CachOfCachingPolicy(
            alpha=float(args.cache_alpha),
            rho=float(args.cache_rho),
            beta=float(args.cache_beta),
            priority_mode=str(args.cache_priority_mode),
            knapsack_mode=str(args.cache_knapsack_mode),
            enable_collaboration=not bool(args.disable_cache_collaboration),
            normalize_history=bool(args.cache_normalize_history),
            normalize_demand=bool(args.cache_normalize_demand),
            normalize_utility=bool(args.cache_normalize_utility),
            neighbor_map=cache_neighbor_map,
            verbose=bool(args.cache_verbose),
            default_app_ddl=float(args.app_ddl),
            log_fn=_log,
        )

    cache_run_tag = (
        f"d3qnlr_{args.D3QN_lr}"
        if cache_policy_name == "d3qn"
        else f"alpha_{args.cache_alpha}_rho_{args.cache_rho}_beta_{args.cache_beta}_{args.cache_priority_mode}"
    )
    result_dir = PROJECT_ROOT / "examples" / "DAG_examples" / "Cache_HJSSORA" / 'Output' / f"{args.nodes}Nodes_{args.wireless_nodes}WirelessNodes_ppolr_{args.ppo_lr}_{cache_policy_name}_{cache_run_tag}"
    model_dir = result_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    best_weighted_metric = float("inf")
    best_episode_idx = -1

    for episode in range(args.episodes):
        print(f"\n=== Episode {episode + 1}/{args.episodes} ===")
        print(f"[Cache] policy={cache_policy_name}")
        if hasattr(cache_policy, "reset_episode"):
            cache_policy.reset_episode()

        env = create_env(
            scenario,
            enable_logging=VERBOSE,
            compute_allocation_mode=compute_mode,
            event_cpu_reuse_factor=float(args.event_cpu_reuse_factor),
        )

        # Optional: auto-load pretrained service dependency GAT and encode slot graphs in run_episode.
        ckpt_path = Path(str(args.pretrained_service_gat))
        should_try_encode = bool(args.encode_service_graphs) or ckpt_path.exists()
        service_seq_encoder: Optional[ServiceDependencySequenceEncoder] = None
        if should_try_encode:
            try:
                encoder = load_pretrained_service_dependency_gat_encoder(str(ckpt_path), device=args.device)
                service_seq_encoder = ServiceDependencySequenceEncoder(
                    graph_encoder=encoder,
                    window_size=int(args.window_size),
                    lstm_hidden_dim=128,
                    lstm_layers=1,
                    dropout=0.0,
                    device=args.device,
                )
            except Exception as e:
                print(f"[ServiceGAT] skip (failed to init encoder): {e}")

        episode_seed = int(args.seed) + int(episode)
        train_policy = (int(episode) + 1) % int(args.ppo_update_every) == 0
        filtered_task_info, summary, slot_service_dependency_graphs, slot_service_state_by_slot = run_episode(
            env=env,
            scenario=scenario,
            dag_templates=dag_templates,
            policy=policies_by_agent,
            seed=episode_seed,
            task_arrival_prob=float(args.task_arrival_prob),
            num_slots=int(args.num_slots),
            time_step=args.time_step,
            max_steps=int(args.max_steps),
            train_policy=train_policy,
            service_seq_encoder=service_seq_encoder,
            cache_policy=cache_policy,
            cache_train_freq=int(args.cache_train_freq),
            cache_update_every=int(args.cache_update_every),
            app_ddl=float(args.app_ddl),
            ddl_norm_ref=float(args.app_ddl),
            energy_norm_ref=float(args.energy_norm_ref),
        )


        print(
            f"AppsCreated={summary['apps_created']}, TasksCreated={summary['tasks_created']}, "
            f"Completed={summary['completed']}, Failed={summary['failed']}, "
            f"DAG Makespan(S) (count={summary['dag_makespan_count']}): "
            f"min={summary['dag_makespan_min']:.4f}, avg={summary['dag_makespan_avg']:.4f}, max={summary['dag_makespan_max']:.4f}, "
            # f"AvgLatency={m2.eval(filtered_task_info):.4f},"
            f"AppSuccessRate={summary['app_success_rate']:.4f}, "
            f"Weighted_MakeSpan_Energy={summary['Weighted_MakeSpan_Energy']:.4f}, "
            f"Weighted_MakeSpan_Energy_TD={summary['Weighted_MakeSpan_Energy_TD']:.4f}, \n"
            f"CacheRewardAvg={summary['cache_reward_avg']:.4f}, CacheHitRateAvg={summary['cache_hit_rate_avg']:.4f}, CacheFetchCostAvg={summary['cache_fetch_cost_avg']:.4f},\n"
            f"Energy(J) (total={summary['app_energy_total']:.2f}, avg={summary['app_energy_avg']:.6f}, ExeAvg={summary['app_exe_energy_avg']:.6f}, TransAvg={summary['app_trans_energy_avg']:.6f})"
            )
        _log(f"SimNow={summary['simulation_now']:.2f}")
        episode_summaries.append(_attach_export_metadata({
            "episode": int(episode),
            "num_slots": int(summary["num_slots"]),
            "completed_dags": int(summary["dag_makespan_count"]),
            "completed_tasks": int(summary["completed"]),
            "Weighted_MakeSpan_Energy": float(summary['Weighted_MakeSpan_Energy']),
            "Weighted_MakeSpan_Energy_TD": float(summary['Weighted_MakeSpan_Energy_TD']),
            "dag_makespan_avg(S)": float(summary["dag_makespan_avg"]),
            "energy_norm_ref": float(summary["energy_norm_ref"]),
            "app_success_rate": float(summary["app_success_rate"]),
            "app_energy_total(J)": float(summary["app_energy_total"]),
            "app_energy_avg(J)": float(summary["app_energy_avg"]),
            "app_exe_energy_avg(J)": float(summary["app_exe_energy_avg"]),
            "app_trans_energy_avg(J)": float(summary["app_trans_energy_avg"]),
            "cache_hit_rate_avg": float(summary["cache_hit_rate_avg"]),
            "tasks_by_node": summary["tasks_by_node"],
        }, export_metadata))

        current_weighted_metric = float(summary["Weighted_MakeSpan_Energy"])
        current_Energy = float(summary["app_energy_total"])
        current_makespan = float(summary["dag_makespan_avg"])
        if math.isfinite(current_weighted_metric) and current_weighted_metric < best_weighted_metric:
        #if math.isfinite(current_weighted_metric) and current_Energy <= 23 and current_makespan <= 4 and current_weighted_metric < best_weighted_metric:
            best_weighted_metric = current_weighted_metric
            best_episode_idx = int(episode)
            print(
                    f"[BEST] New best episode={best_episode_idx + 1}, "
                    f"Weighted_MakeSpan_Energy={best_weighted_metric:.6f}; saving models..."
            )
            for agent_name, agent_policy in policies_by_agent.items():
                    ppo_path = model_dir / f"ppo_{agent_name}_ppolr_{args.ppo_lr}_best.pt"
                    agent_policy.save(str(ppo_path))
            if cache_policy is not None:
                    cache_path = (
                    model_dir / f"d3qn_cache_d3qnlr_{args.D3QN_lr}_best.pt"
                    if cache_policy_name == "d3qn"
                    else model_dir / "cachof_cache_best.json"
                    )
                    cache_policy.save(str(cache_path))

        env.close()

    if best_episode_idx >= 0:
        print(
            f"[BEST] Final best episode={best_episode_idx + 1}, "
            f"Weighted_MakeSpan_Energy={best_weighted_metric:.6f}, "
            f"models saved in: {model_dir}"
        )
    else:
        print("[BEST] No valid finite Weighted_MakeSpan_Energy found; best-model files were not updated.")

    csv_path, png_path = _save_and_plot_episode_summaries(
        episode_summaries=episode_summaries,
        episodes=int(args.episodes),
        arrival_prob=float(args.task_arrival_prob),
        d3qn_lr=float(args.D3QN_lr),
        ppo_lr=float(args.ppo_lr),
        nodes=args.nodes,
        wireless_nodes=args.wireless_nodes,
        out_dir=result_dir,
        export_metadata=export_metadata,
    )

    print(f"[SAVE] Episode summary CSV: {csv_path}")
    print(f"[SAVE] Episode curves PNG: {png_path}")

if __name__ == "__main__":
    main()
