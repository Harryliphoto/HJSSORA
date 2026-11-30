"""Layered random DAG generation tailored for RayCloudSim.

This module reinterprets the core idea of daggen for RayCloudSim instead of
translating the original C implementation line by line.

Design goals:
- Preserve daggen's layered random DAG philosophy.
- Expose graph size, width, regularity, density, and jump-span controls.
- Remove communication-edge cost modeling entirely.
- Represent only real subtasks; no transfer nodes, no synthetic edge costs.
- Integrate directly with RayCloudSim's ``Task`` and ``Application`` classes.
"""

from __future__ import annotations

import math
import random
import uuid
import json
import os
from dataclasses import dataclass, field
from dataclasses import asdict
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx

from core.GlobalParameter import GlobalParameter
from core.task import Application, Task, normalize_service_category


NodeId = int
Edge = Tuple[NodeId, NodeId]


@dataclass
class LayeredDAGConfig:
    """Configuration for layered random DAG generation.

    Parameters intentionally align with the daggen philosophy rather than the
    previous RayCloudSim generator's Start/Exit-centric structure.
    """

    n_tasks: int = 20
    fat: float = 0.5
    regularity: float = 0.8
    density: float = 0.5
    jump: int = 1
    seed: Optional[int] = None

    task_size_range: Tuple[int, int] = GlobalParameter.Task_size
    cycles_per_bit_range: Tuple[int, int] = GlobalParameter.Cycles_Per_bit_range
    trans_bit_rate_range: Tuple[int, int] = (1_000_000, 10_000_000)
    application_ddl_range: Tuple[int, int] = GlobalParameter.DDL
    src_name: str = "n0"

    service_categories: Sequence[str] = field(
        default_factory=GlobalParameter.get_default_service_categories
    )
    service_category_weights: Optional[Sequence[float]] = field(
        default_factory=lambda: list(GlobalParameter.Service_CategoryWeights)
    )

    x_spacing: float = 3.0
    y_spacing: float = 2.0
    application_id_prefix: str = "layered-dag"

    def __post_init__(self) -> None:
        normalized_services = [
            normalize_service_category(value) for value in self.service_categories
        ]
        normalized_services = [value for value in normalized_services if value]

        raw_weights = list(self.service_category_weights or [])
        if len(raw_weights) != len(normalized_services):
            raw_weights = [1.0] * len(normalized_services)

        unique_services: List[str] = []
        unique_weights: List[float] = []
        service_index: Dict[str, int] = {}
        for service_name, weight in zip(normalized_services, raw_weights):
            if service_name in service_index:
                unique_weights[service_index[service_name]] += weight
                continue
            service_index[service_name] = len(unique_services)
            unique_services.append(service_name)
            unique_weights.append(weight if weight > 0 else 1.0)

        self.service_categories = unique_services
        self.service_category_weights = unique_weights

        if self.n_tasks <= 0:
            raise ValueError("n_tasks must be positive.")
        if not 0.0 <= self.fat <= 1.0:
            raise ValueError("fat must be within [0.0, 1.0].")
        if not 0.0 <= self.regularity <= 1.0:
            raise ValueError("regularity must be within [0.0, 1.0].")
        if not 0.0 <= self.density <= 1.0:
            raise ValueError("density must be within [0.0, 1.0].")
        if self.jump <= 0:
            raise ValueError("jump must be positive.")
        if self.task_size_range[0] > self.task_size_range[1]:
            raise ValueError("task_size_range must be ordered as (min, max).")
        if self.cycles_per_bit_range[0] > self.cycles_per_bit_range[1]:
            raise ValueError("cycles_per_bit_range must be ordered as (min, max).")
        if self.trans_bit_rate_range[0] > self.trans_bit_rate_range[1]:
            raise ValueError("trans_bit_rate_range must be ordered as (min, max).")
        if self.application_ddl_range[0] > self.application_ddl_range[1]:
            raise ValueError("application_ddl_range must be ordered as (min, max).")
        if not self.service_categories:
            raise ValueError("service_categories must not be empty.")

        unique_service_count = len(self.service_categories)
        if self.n_tasks > unique_service_count:
            raise ValueError(
                "n_tasks cannot exceed the number of unique service categories in one DAG."
            )
        if not any(weight > 0 for weight in self.service_category_weights):
            self.service_category_weights = [1.0] * len(self.service_categories)


@dataclass
class LayeredDAG:
    """Pure precedence DAG containing only real subtasks."""

    config: LayeredDAGConfig
    tasks: Dict[NodeId, Task]
    edges: List[Edge]
    layers: List[List[NodeId]]
    level_of: Dict[NodeId, int]
    position: Dict[NodeId, Tuple[float, float]]
    application_id: str
    generation_time: str
    ddl: int
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def node_ids(self) -> List[NodeId]:
        return sorted(self.tasks)

    @property
    def roots(self) -> List[NodeId]:
        indegree = {node_id: 0 for node_id in self.tasks}
        for _, child in self.edges:
            indegree[child] += 1
        return [node_id for node_id in self.node_ids if indegree[node_id] == 0]

    @property
    def sinks(self) -> List[NodeId]:
        outdegree = {node_id: 0 for node_id in self.tasks}
        for parent, _ in self.edges:
            outdegree[parent] += 1
        return [node_id for node_id in self.node_ids if outdegree[node_id] == 0]

    def to_networkx(self) -> nx.DiGraph:
        graph = nx.DiGraph()
        for node_id, task in self.tasks.items():
            graph.add_node(
                node_id,
                task=task,
                level=self.level_of[node_id],
                service_category=task.service_category,
            )
        graph.add_edges_from(self.edges)
        return graph

    def to_dict(self) -> Dict[str, object]:
        node_attributes: Dict[str, Dict[str, object]] = {}
        serialized_tasks: Dict[str, Dict[str, object]] = {}

        for node_id in self.node_ids:
            task = self.tasks[node_id]
            node_key = str(node_id)
            node_attributes[node_key] = {
                "service_category": task.service_category,
                "task_size": task.task_size,
                "cycles_per_bit": task.cycles_per_bit,
                "trans_bit_rate": task.trans_bit_rate,
                "src_name": task.src_name,
                "task_name": task.task_name,
                "ddl": task.ddl,
                "level": self.level_of[node_id],
            }
            serialized_tasks[node_key] = {
                "task_id": task.task_id,
                "task_size": task.task_size,
                "cycles_per_bit": task.cycles_per_bit,
                "trans_bit_rate": task.trans_bit_rate,
                "src_name": task.src_name,
                "ddl": task.ddl,
                "task_name": task.task_name,
                "service_category": task.service_category,
                "generation_time": task.generation_time,
            }

        return {
            "dag_id": self.application_id,
            "application_id": self.application_id,
            "ddl": self.ddl,
            "generation_time": self.generation_time,
            "edges": [list(edge) for edge in self.edges],
            "tasks": serialized_tasks,
            "position": {str(node_id): list(self.position[node_id]) for node_id in self.node_ids},
            "node_attributes": node_attributes,
            "config_snapshot": asdict(self.config),
            "metadata": {
                **self.metadata,
                "layers": [list(layer) for layer in self.layers],
                "num_layers": len(self.layers),
                "roots": self.roots,
                "sinks": self.sinks,
                "generator": "LayeredDAGGenerator",
            },
        }

    def to_json(self, filepath: str, indent: int = 2) -> str:
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as fp:
            json.dump(self.to_dict(), fp, indent=indent, ensure_ascii=False)
        return filepath

    def validate(self) -> None:
        graph = self.to_networkx()

        if len(self.tasks) != self.config.n_tasks:
            raise ValueError("Task count does not match config.n_tasks.")

        if any(not isinstance(node_id, int) for node_id in self.tasks):
            raise ValueError("LayeredDAG only supports real integer task nodes.")

        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError("Generated graph is not acyclic.")

        task_ids = set(self.tasks)
        for parent, child in self.edges:
            if parent not in task_ids or child not in task_ids:
                raise ValueError("Edges must reference existing task nodes only.")
            span = self.level_of[child] - self.level_of[parent]
            if span <= 0:
                raise ValueError("Edges must always point from a lower layer to a higher layer.")
            if span > self.config.jump:
                raise ValueError("An edge exceeds the configured jump span.")

        if any(str(node_id).lower() in {"start", "exit"} for node_id in self.tasks):
            raise ValueError("Synthetic Start/Exit nodes are not allowed in LayeredDAG.")

    def to_application(self) -> Application:
        application = Application(
            application_id=self.application_id,
            ddl=self.ddl,
            metadata={
                "generation_time": self.generation_time,
                "layers": [list(layer) for layer in self.layers],
                "generator": self.__class__.__name__,
                **self.metadata,
            },
        )

        for node_id in self.node_ids:
            application.add_task(_clone_task(self.tasks[node_id]), task_key=node_id)

        for parent, child in self.edges:
            application.add_dependency(parent, child)

        application.validate_dag(raise_on_error=True)
        return application


def _clone_task(task: Task) -> Task:
    return Task(
        id=task.id,
        task_size=task.task_size,
        cycles_per_bit=task.cycles_per_bit,
        trans_bit_rate=task.trans_bit_rate,
        src_name=task.src_name,
        ddl=task.ddl,
        task_name=task.task_name,
        service_category=task.service_category,
        generation_time=task.generation_time,
    )


class LayeredDAGGenerator:
    """Generate layered precedence DAGs for RayCloudSim applications."""

    def __init__(self, config: Optional[LayeredDAGConfig] = None):
        self.config = config or LayeredDAGConfig()
        self._rng = random.Random(self.config.seed)

    def generate(self) -> LayeredDAG:
        layer_sizes = self._sample_layer_sizes()
        layers, level_of = self._materialize_layers(layer_sizes)
        edges = self._generate_edges(layers, level_of)
        position = self._build_positions(layers)

        generation_time = datetime.now().isoformat()
        ddl = self._rng.randint(*self.config.application_ddl_range)
        application_id = f"{self.config.application_id_prefix}-{uuid.uuid4().hex[:8]}"
        service_categories = self._sample_unique_service_categories()
        tasks = self._build_tasks(generation_time, ddl, service_categories)

        dag = LayeredDAG(
            config=self.config,
            tasks=tasks,
            edges=edges,
            layers=layers,
            level_of=level_of,
            position=position,
            application_id=application_id,
            generation_time=generation_time,
            ddl=ddl,
            metadata={
                "layer_sizes": layer_sizes,
                "num_layers": len(layers),
            },
        )
        dag.validate()
        return dag

    def plot_dag(
        self,
        dag: LayeredDAG,
        save_path: Optional[str] = None,
        show: bool = False,
        show_service_categories: bool = True,
    ) -> str:
        if save_path is None:
            save_path = f"{dag.application_id}.png"

        extension = os.path.splitext(save_path)[1].lower()
        if extension.lower() not in {".png", ".jpg", ".jpeg"}:
            save_path = f"{save_path}.png"

        directory = os.path.dirname(save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        self._plot_dag_matplotlib(
            dag,
            save_path,
            show=show,
            show_service_categories=show_service_categories,
        )

        return save_path

    def _plot_dag_matplotlib(
        self,
        dag: LayeredDAG,
        save_path: str,
        *,
        show: bool,
        show_service_categories: bool,
    ) -> None:
        import matplotlib

        matplotlib.use("Agg", force=True)
        from matplotlib import pyplot as plt
        from matplotlib.patches import Patch

        service_colors = {
            "A": "#FF6B6B",
            "B": "#4ECDC4",
            "C": "#45B7D1",
            "D": "#96CEB4",
            "E": "#FFEAA7",
            "F": "#DDA0DD",
            "G": "#98D8C8",
            "H": "#F7DC6F",
            "I": "#FFB3E6",
            "J": "#C7CEEA",
        }

        graph = dag.to_networkx()
        fig_width, fig_height = self._figure_size(dag)
        figure, axis = plt.subplots(figsize=(fig_width, fig_height), dpi=300)
        axis.set_axis_off()

        node_colors: List[str] = []
        node_labels: Dict[NodeId, str] = {}
        used_categories: Set[str] = set()

        for node_id in dag.node_ids:
            category = normalize_service_category(dag.tasks[node_id].service_category)
            if show_service_categories:
                node_colors.append(service_colors.get(category, "#D3D3D3"))
                node_labels[node_id] = f"{node_id}\n{category}"
                used_categories.add(category)
            else:
                node_colors.append("#BFD6FE")
                node_labels[node_id] = str(node_id)

        nx.draw_networkx_edges(
            graph,
            pos=dag.position,
            ax=axis,
            arrows=True,
            edge_color="#6B7280",
            arrowsize=20,
            width=2.0,
            arrowstyle="->",
            connectionstyle="arc3,rad=0.02",
            node_size=2200,
            min_source_margin=18,
            min_target_margin=18,
        )
        nx.draw_networkx_nodes(
            graph,
            pos=dag.position,
            ax=axis,
            node_color=node_colors,
            node_size=1400,
            edgecolors="#111827",
            linewidths=1.5,
        )
        nx.draw_networkx_labels(
            graph,
            pos=dag.position,
            labels=node_labels,
            ax=axis,
            font_size=9,
            font_weight="bold",
        )

        axis.margins(x=0.2, y=0.2)
        axis.set_title("Layered DAG", fontsize=16, pad=18)

        if show_service_categories and used_categories:
            legend_elements = [
                Patch(facecolor=service_colors.get(category, "#D3D3D3"), edgecolor="#374151", label=category)
                for category in sorted(used_categories)
            ]
            axis.legend(
                handles=legend_elements,
                loc="center left",
                bbox_to_anchor=(1.01, 0.5),
                frameon=False,
                borderaxespad=0.0,
                handlelength=1.0,
                handletextpad=0.4,
            )
            figure.subplots_adjust(right=0.84)

        format_map = {
            ".png": "png",
            ".jpg": "jpeg",
            ".jpeg": "jpeg",
        }
        figure.savefig(
            save_path,
            format=format_map.get(os.path.splitext(save_path)[1].lower(), "png"),
            bbox_inches="tight",
            pad_inches=0.35,
        )

        if show:
            plt.show()
        plt.close(figure)

    def _figure_size(self, dag: LayeredDAG) -> Tuple[float, float]:
        layer_count = max(1, len(dag.layers))
        max_layer_width = max((len(layer) for layer in dag.layers), default=1)
        fig_width = max(8.0, min(18.0, 2.4 * layer_count + 3.0))
        fig_height = max(5.0, min(12.0, 1.5 * max_layer_width + 2.5))
        return fig_width, fig_height

    def export_dag(
        self,
        dag: Optional[LayeredDAG] = None,
        output_dir: str = "examples/artifacts/layered_dag_demo",
        stem: Optional[str] = None,
        show: bool = False,
    ) -> Dict[str, str]:
        if dag is None:
            dag = self.generate()

        os.makedirs(output_dir, exist_ok=True)
        file_stem = stem or dag.application_id
        json_path = os.path.join(output_dir, f"{file_stem}.json")
        png_path = os.path.join(output_dir, f"{file_stem}.png")

        dag.to_json(json_path)
        self.plot_dag(dag, save_path=png_path, show=show)

        return {
            "json": json_path,
            "visualization": png_path,
        }

    def _sample_layer_sizes(self) -> List[int]:
        if self.config.n_tasks == 1:
            return [1]

        target_width = max(1, int(math.floor(math.exp(self.config.fat * math.log(self.config.n_tasks)))))
        variation = 1.0 - self.config.regularity

        sizes: List[int] = []
        remaining = self.config.n_tasks
        while remaining > 0:
            sampled = self._sample_around(target_width, variation)
            sampled = max(1, min(sampled, remaining))
            sizes.append(sampled)
            remaining -= sampled

        if len(sizes) > 1 and sizes[-1] == 1 and sizes[-2] > 1 and self.config.regularity >= 0.5:
            sizes[-2] -= 1
            sizes[-1] += 1

        return sizes

    def _sample_around(self, base: int, variation: float) -> int:
        if base <= 1 or variation <= 0.0:
            return max(1, base)

        lower = max(1, int(math.floor(base * (1.0 - variation))))
        upper = max(lower, int(math.ceil(base * (1.0 + variation))))
        return self._rng.randint(lower, upper)

    def _materialize_layers(self, layer_sizes: Sequence[int]) -> Tuple[List[List[NodeId]], Dict[NodeId, int]]:
        layers: List[List[NodeId]] = []
        level_of: Dict[NodeId, int] = {}
        next_node_id = 1

        for level, size in enumerate(layer_sizes):
            layer = list(range(next_node_id, next_node_id + size))
            layers.append(layer)
            for node_id in layer:
                level_of[node_id] = level
            next_node_id += size

        return layers, level_of

    def _generate_edges(self, layers: Sequence[Sequence[NodeId]], level_of: Dict[NodeId, int]) -> List[Edge]:
        edge_set: Set[Edge] = set()
        outdegree: Dict[NodeId, int] = {node_id: 0 for layer in layers for node_id in layer}

        for level in range(1, len(layers)):
            current_layer = list(layers[level])
            immediate_parents = list(layers[level - 1])
            candidate_parents = self._candidate_parents(layers, level)

            for child in current_layer:
                target_count = self._target_parent_count(immediate_parents, candidate_parents)
                parents = self._sample_parents(immediate_parents, candidate_parents, target_count)
                for parent in parents:
                    edge_set.add((parent, child))
                    outdegree[parent] += 1

        self._ensure_forward_progress(layers, edge_set, outdegree)

        edges = sorted(
            edge_set,
            key=lambda edge: (level_of[edge[0]], edge[0], level_of[edge[1]], edge[1]),
        )
        return edges

    def _candidate_parents(self, layers: Sequence[Sequence[NodeId]], level: int) -> List[NodeId]:
        first_level = max(0, level - self.config.jump)
        candidates: List[NodeId] = []
        for candidate_level in range(first_level, level):
            candidates.extend(layers[candidate_level])
        return candidates

    def _target_parent_count(
        self,
        immediate_parents: Sequence[NodeId],
        candidate_parents: Sequence[NodeId],
    ) -> int:
        base_ceiling = max(1, int(math.ceil(self.config.density * len(immediate_parents))))
        target = 1 + self._rng.randint(0, base_ceiling - 1) if base_ceiling > 1 else 1

        extra_candidates = max(0, len(candidate_parents) - len(immediate_parents))
        if self.config.jump > 1 and extra_candidates > 0:
            extra_ceiling = int(math.ceil(self.config.density * extra_candidates))
            if extra_ceiling > 0:
                target += self._rng.randint(0, extra_ceiling)

        return min(len(candidate_parents), max(1, target))

    def _sample_parents(
        self,
        immediate_parents: Sequence[NodeId],
        candidate_parents: Sequence[NodeId],
        target_count: int,
    ) -> Set[NodeId]:
        parents: Set[NodeId] = {self._rng.choice(list(immediate_parents))}
        if len(parents) >= target_count:
            return parents

        remaining_candidates = [node_id for node_id in candidate_parents if node_id not in parents]
        sample_size = min(target_count - len(parents), len(remaining_candidates))
        if sample_size > 0:
            parents.update(self._rng.sample(remaining_candidates, sample_size))
        return parents

    def _ensure_forward_progress(
        self,
        layers: Sequence[Sequence[NodeId]],
        edge_set: Set[Edge],
        outdegree: Dict[NodeId, int],
    ) -> None:
        last_level = len(layers) - 1
        for level, layer in enumerate(layers[:-1]):
            for node_id in layer:
                if outdegree[node_id] > 0:
                    continue

                max_target_level = min(last_level, level + self.config.jump)
                target_level = level + 1 if level + 1 <= max_target_level else max_target_level
                target_candidates = list(layers[target_level])
                if not target_candidates:
                    continue

                child = self._rng.choice(target_candidates)
                edge = (node_id, child)
                if edge not in edge_set:
                    edge_set.add(edge)
                    outdegree[node_id] += 1

    def _build_positions(self, layers: Sequence[Sequence[NodeId]]) -> Dict[NodeId, Tuple[float, float]]:
        position: Dict[NodeId, Tuple[float, float]] = {}
        for level, layer in enumerate(layers):
            center_offset = (len(layer) - 1) / 2.0
            for index, node_id in enumerate(layer):
                x = level * self.config.x_spacing
                y = (center_offset - index) * self.config.y_spacing
                position[node_id] = (x, y)
        return position

    def _build_tasks(
        self,
        generation_time: str,
        ddl: int,
        service_categories: Sequence[str],
    ) -> Dict[NodeId, Task]:
        tasks: Dict[NodeId, Task] = {}

        for node_id, service_category in enumerate(service_categories, start=1):
            task_size = self._rng.randint(*self.config.task_size_range)
            cycles_per_bit = self._rng.randint(*self.config.cycles_per_bit_range)
            trans_bit_rate = self._rng.randint(*self.config.trans_bit_rate_range)

            tasks[node_id] = Task(
                id=node_id,
                task_size=task_size,
                cycles_per_bit=cycles_per_bit,
                trans_bit_rate=trans_bit_rate,
                src_name=Task.normalize_src_name(self.config.src_name),
                ddl=ddl,
                task_name=f"{service_category}_task_{node_id}",
                service_category=service_category,
                generation_time=generation_time,
            )

        return tasks

    def _sample_unique_service_categories(self) -> List[str]:
        categories = list(self.config.service_categories)
        weights = list(self.config.service_category_weights or [1.0] * len(categories))

        selected: List[str] = []
        for _ in range(self.config.n_tasks):
            index = self._rng.choices(range(len(categories)), weights=weights, k=1)[0]
            selected.append(categories.pop(index))
            weights.pop(index)
        return selected


def generate_layered_application(config: Optional[LayeredDAGConfig] = None) -> Application:
    """Convenience helper that returns an Application directly."""

    dag = LayeredDAGGenerator(config).generate()
    return dag.to_application()
