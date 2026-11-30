from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from core.task import Application, Task


@dataclass
class GTOAChromosome:
    order: List[int]
    offloading: List[str]
    fitness: float = float("inf")
    feasible: bool = False


@dataclass
class _AppEvalState:
    app: Application
    start_time: float
    deadline: float
    baseline_finish: float


@dataclass
class GTOAProblemState:
    tasks: List[Task]
    feasible_nodes_by_task: Dict[int, List[str]]
    rank_by_task: Dict[int, float]
    ready_time_by_task: Dict[int, float]
    task_to_app_key: Dict[int, str]
    app_states: Dict[str, _AppEvalState]
    now: float
    slot_index: int
    frame_index: int


class GTOAOffloadingPolicy:
    """Genetic-task-offloading baseline compatible with MAPPO action API.

    The class keeps the same call pattern as PPO policies used in HJSSORA:
    - ``select_actions(tasks, candidates_list)``
    - ``action_to_node_name(action)``

    It also provides no-op training hooks (``store_transition``, ``update``, etc.)
    so it can be dropped into existing loops without changing caching or resource
    allocation modules.
    """

    def __init__(
        self,
        *,
        scenario: Any,
        node_order: Sequence[str],
        pop_size: int = 24,
        max_gen: int = 40,
        crossover_prob: float = 0.85,
        mutation_prob: float = 0.2,
        elite_ratio: float = 0.2,
        tournament_size: int = 2,
        patience: int = 8,
        random_seed: int = 0,
        default_app_deadline: float = 12.0,
        invalid_penalty: float = 1e6,
        deadline_penalty: float = 1e4,
    ) -> None:
        self.scenario = scenario

        # Keep node order stable to preserve action-index semantics.
        base_node_order = [str(name) for name in node_order]
        self._cloud_node_name = self._resolve_cloud_node_name(base_node_order)
        if self._cloud_node_name and self._cloud_node_name not in base_node_order:
            base_node_order = list(base_node_order) + [self._cloud_node_name]

        self.node_order = list(base_node_order)
        self._node_to_action = {name: idx for idx, name in enumerate(self.node_order)}

        self.pop_size = max(4, int(pop_size))
        self.max_gen = max(1, int(max_gen))
        self.crossover_prob = min(max(float(crossover_prob), 0.0), 1.0)
        self.mutation_prob = min(max(float(mutation_prob), 0.0), 1.0)
        self.elite_ratio = min(max(float(elite_ratio), 0.0), 1.0)
        self.tournament_size = max(2, int(tournament_size))
        self.patience = max(1, int(patience))
        self.default_app_deadline = max(float(default_app_deadline), 1e-9)
        self.invalid_penalty = max(float(invalid_penalty), 1.0)
        self.deadline_penalty = max(float(deadline_penalty), 1.0)

        self.random_seed = int(random_seed)
        self._rng = random.Random(self.random_seed)

        self._ctx_env: Any = None
        self._ctx_slot_index: int = 0
        self._ctx_frame_index: int = 0
        self._ctx_app_deadline: float = self.default_app_deadline
        self._last_best_fitness: float = float("nan")

    # ---------------------------------------------------------------------
    # Public API compatible with existing MAPPO call sites
    # ---------------------------------------------------------------------
    def reset_episode(self) -> None:
        return None

    def store_transition(self, **_: Any) -> None:
        return None

    def finish_episode(self, terminal_reward: float) -> None:
        _ = terminal_reward
        return None

    def update(self) -> Dict[str, float]:
        return {}

    def save(self, path: str) -> None:
        payload = {
            "policy": "GTOA-HJSSORA",
            "random_seed": int(self.random_seed),
            "pop_size": int(self.pop_size),
            "max_gen": int(self.max_gen),
            "crossover_prob": float(self.crossover_prob),
            "mutation_prob": float(self.mutation_prob),
            "elite_ratio": float(self.elite_ratio),
            "tournament_size": int(self.tournament_size),
            "patience": int(self.patience),
            "last_best_fitness": float(self._last_best_fitness),
            "node_order": list(self.node_order),
            "cloud_node": self._cloud_node_name,
        }
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def set_slot_context(
        self,
        *,
        slot_index: int,
        frame_index: int,
        env: Any,
        app_deadline: Optional[float] = None,
    ) -> None:
        self._ctx_slot_index = int(slot_index)
        self._ctx_frame_index = int(frame_index)
        self._ctx_env = env
        if app_deadline is not None:
            self._ctx_app_deadline = max(float(app_deadline), 1e-9)

    def action_to_node_name(self, action: int) -> str:
        return self.node_order[int(action)]

    def build_action_mask(self, candidates: Sequence[str]) -> List[int]:
        candidate_set = {str(name) for name in candidates}
        return [1 if name in candidate_set else 0 for name in self.node_order]

    def build_feasible_nodes(self, task: Task, candidates: Sequence[str]) -> List[str]:
        task_service = self._task_service(task)
        scenario_nodes = self._scenario_nodes()

        candidate_names: List[str] = []
        for name in candidates:
            text = str(name)
            if text in scenario_nodes and text in self._node_to_action:
                candidate_names.append(text)

        # Fallback to known action nodes when candidate list is absent.
        if not candidate_names:
            candidate_names = [name for name in self.node_order if name in scenario_nodes]

        feasible_set = set()
        for node_name in candidate_names:
            node = scenario_nodes.get(node_name)
            if node is None:
                continue
            if bool(getattr(node, "is_cloud", False)):
                feasible_set.add(node_name)
                continue
            if hasattr(node, "has_service") and node.has_service(task_service):
                feasible_set.add(node_name)

        # Model adaptation required by GTOA-HJSSORA: CS is always feasible.
        if self._cloud_node_name and self._cloud_node_name in scenario_nodes:
            feasible_set.add(self._cloud_node_name)

        if not feasible_set and candidate_names:
            # Keep algorithm robust: if nothing is feasible, retain provided candidates.
            feasible_set.update(candidate_names)

        return [name for name in self.node_order if name in feasible_set]

    def select_action(self, task: Task, candidates: Sequence[str]):
        result = self.select_actions([task], [list(candidates)])
        return result[0]

    def select_actions(self, tasks: Sequence[Task], candidates_list: Sequence[Sequence[str]]):
        if not tasks:
            return []

        state = self._build_problem_state(tasks, candidates_list)
        best = self._run_genetic_search(state)
        fitness, action_by_task, _ = self.decode_and_evaluate(best, state)
        self._last_best_fitness = float(fitness)

        results = []
        for idx, task in enumerate(state.tasks):
            feasible = state.feasible_nodes_by_task.get(idx, [])
            node_name = action_by_task.get(idx)
            if node_name not in feasible:
                node_name = self._fallback_node(feasible)
            action = int(self._node_to_action.get(node_name, 0))
            obs = {
                "slot_index": int(state.slot_index),
                "frame_index": int(state.frame_index),
                "task_index": int(idx),
                "rank": float(state.rank_by_task.get(idx, 0.0)),
                "gtoa_fitness": float(fitness),
            }
            mask = self.build_action_mask(feasible)
            results.append((action, obs, 0.0, float(-fitness), mask))
        return results

    def compute_dependency_ranks(self, app: Application) -> Dict[Any, float]:
        """Compute dependency-aware rank for all unfinished regular nodes in one DAG."""
        try:
            topo_order = list(app.topological_sort())
        except Exception:
            topo_order = list(app.tasks.keys())

        completed = set(getattr(app, "_completed", set()))
        remaining_nodes = [
            node_id
            for node_id in topo_order
            if node_id not in completed and not self._is_special_task_id(node_id)
        ]
        if not remaining_nodes:
            return {}

        now = float(self._current_time())
        min_delay_by_node: Dict[Any, float] = {}
        for node_id in remaining_nodes:
            task_obj = app.tasks.get(node_id)
            if task_obj is None:
                continue
            feasible = self.build_feasible_nodes(task_obj, self.node_order)
            min_delay_by_node[node_id] = self._estimate_min_delay_for_task(task_obj, feasible, now)

        rank_by_node: Dict[Any, float] = {}
        remaining_set = set(remaining_nodes)
        for node_id in reversed(topo_order):
            if node_id not in remaining_set:
                continue
            successors = [
                succ_id
                for succ_id in app.get_successors(node_id)
                if succ_id in remaining_set and not self._is_special_task_id(succ_id)
            ]
            base = float(min_delay_by_node.get(node_id, 0.0))
            if not successors:
                rank_by_node[node_id] = base
            else:
                rank_by_node[node_id] = base + max(float(rank_by_node.get(succ_id, 0.0)) for succ_id in successors)
        return rank_by_node

    def repair_chromosome(self, chromosome: GTOAChromosome, state: GTOAProblemState) -> GTOAChromosome:
        n = len(state.tasks)
        if n == 0:
            return GTOAChromosome(order=[], offloading=[])

        repaired_order: List[int] = []
        seen = set()
        for value in chromosome.order:
            idx = int(value)
            if 0 <= idx < n and idx not in seen:
                repaired_order.append(idx)
                seen.add(idx)
        for idx in range(n):
            if idx not in seen:
                repaired_order.append(idx)

        repaired_offloading: List[str] = []
        source_offloading = list(chromosome.offloading)
        for pos, task_idx in enumerate(repaired_order):
            feasible = list(state.feasible_nodes_by_task.get(task_idx, []))
            gene = source_offloading[pos] if pos < len(source_offloading) else None
            if gene not in feasible:
                gene = self._fallback_node(feasible, random_pick=True)
            repaired_offloading.append(str(gene))

        return GTOAChromosome(order=repaired_order, offloading=repaired_offloading)

    def decode_and_evaluate(
        self,
        chromosome: GTOAChromosome,
        state: GTOAProblemState,
    ) -> Tuple[float, Dict[int, str], bool]:
        n = len(state.tasks)
        if n == 0:
            return 0.0, {}, True

        chrom = self.repair_chromosome(chromosome, state)
        now = float(state.now)

        node_available: Dict[str, float] = {}
        for node_name in self.node_order:
            node_available[node_name] = self._estimate_node_available_time(node_name, now)

        node_assigned_count: Dict[str, int] = {name: 0 for name in self.node_order}

        finish_by_task_idx: Dict[int, float] = {}
        action_by_task_idx: Dict[int, str] = {}
        app_finish_pred: Dict[str, float] = {
            app_key: float(app_state.baseline_finish)
            for app_key, app_state in state.app_states.items()
        }

        penalties = 0.0
        feasible = True

        for pos, task_idx in enumerate(chrom.order):
            task = state.tasks[task_idx]
            app_key = state.task_to_app_key.get(task_idx, "")
            app_state = state.app_states.get(app_key)

            feasible_nodes = list(state.feasible_nodes_by_task.get(task_idx, []))
            selected_node = chrom.offloading[pos] if pos < len(chrom.offloading) else None
            if selected_node not in feasible_nodes:
                penalties += self.invalid_penalty
                feasible = False
                selected_node = self._fallback_node(feasible_nodes)

            ready_time = max(float(state.ready_time_by_task.get(task_idx, now)), now)
            ready_time = max(ready_time, self._ready_time_from_predicted_predecessors(task, finish_by_task_idx, state, now))

            transfer_time = self._estimate_transmission_time(task, selected_node)
            if not math.isfinite(transfer_time) or transfer_time < 0:
                penalties += self.invalid_penalty
                feasible = False
                transfer_time = self.invalid_penalty

            is_parallel = self._is_parallel_node(selected_node)
            projected_parallelism = 1
            if is_parallel:
                projected_parallelism = 1 + int(node_assigned_count.get(selected_node, 0))
            compute_time = self._estimate_compute_time(task, selected_node, projected_parallelism)
            if not math.isfinite(compute_time) or compute_time < 0:
                penalties += self.invalid_penalty
                feasible = False
                compute_time = self.invalid_penalty

            if is_parallel:
                est_start = max(ready_time, now)
                est_finish = est_start + transfer_time + compute_time
                node_available[selected_node] = max(node_available.get(selected_node, now), est_finish)
            else:
                est_start = max(ready_time, node_available.get(selected_node, now))
                est_finish = est_start + transfer_time + compute_time
                node_available[selected_node] = est_finish

            node_assigned_count[selected_node] = int(node_assigned_count.get(selected_node, 0)) + 1
            finish_by_task_idx[task_idx] = float(est_finish)
            action_by_task_idx[task_idx] = str(selected_node)

            penalties += self._deadline_penalty(task, est_finish, app_state, now)
            if app_key:
                app_finish_pred[app_key] = max(float(app_finish_pred.get(app_key, now)), float(est_finish))

        if state.app_states:
            tct_values: List[float] = []
            for app_key, app_state in state.app_states.items():
                finish_t = float(app_finish_pred.get(app_key, app_state.baseline_finish))
                tct_values.append(max(0.0, finish_t - app_state.start_time))
            fitness_main = float(sum(tct_values) / float(len(tct_values))) if tct_values else 0.0
        else:
            subtask_finish = [float(v) for v in finish_by_task_idx.values()]
            fitness_main = float(sum(subtask_finish) / float(len(subtask_finish))) if subtask_finish else 0.0

        # Missing decisions are considered infeasible.
        if len(action_by_task_idx) < n:
            penalties += self.invalid_penalty
            feasible = False

        fitness = float(fitness_main + penalties)
        return fitness, action_by_task_idx, feasible

    # ---------------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------------
    def _run_genetic_search(self, state: GTOAProblemState) -> GTOAChromosome:
        population = self._initialize_population(state)
        best: Optional[GTOAChromosome] = None
        best_fitness = float("inf")
        best_feasible_found = False
        stagnant = 0

        for gen in range(self.max_gen):
            for idx, individual in enumerate(population):
                fit, _, feasible = self.decode_and_evaluate(individual, state)
                population[idx] = GTOAChromosome(
                    order=list(individual.order),
                    offloading=list(individual.offloading),
                    fitness=float(fit),
                    feasible=bool(feasible),
                )

            population.sort(key=lambda item: item.fitness)
            current = population[0]
            improved = current.fitness + 1e-12 < best_fitness
            if improved:
                best = GTOAChromosome(
                    order=list(current.order),
                    offloading=list(current.offloading),
                    fitness=float(current.fitness),
                    feasible=bool(current.feasible),
                )
                best_fitness = float(current.fitness)
                best_feasible_found = bool(best_feasible_found or current.feasible)
                stagnant = 0
            else:
                stagnant += 1

            if stagnant >= self.patience:
                break
            if gen >= self.max_gen - 1:
                break

            population = self._next_generation(population, state)

        if best is None:
            return self._fallback_chromosome(state)
        if not bool(best_feasible_found):
            return self._fallback_chromosome(state)
        return best

    def _initialize_population(self, state: GTOAProblemState) -> List[GTOAChromosome]:
        n = len(state.tasks)
        if n == 0:
            return [GTOAChromosome(order=[], offloading=[])]

        base_order = sorted(range(n), key=lambda idx: (-float(state.rank_by_task.get(idx, 0.0)), idx))
        population: List[GTOAChromosome] = []

        # 1) Min-estimated-completion heuristic individual.
        population.append(self._build_seed_chromosome(state, base_order, strategy="min_completion"))

        # 2) ES-preferred individual.
        population.append(self._build_seed_chromosome(state, base_order, strategy="es_preferred"))

        # 3) CS-preferred individual.
        population.append(self._build_seed_chromosome(state, base_order, strategy="cs_preferred"))

        # 4) Remaining random individuals.
        while len(population) < self.pop_size:
            perturbed_order = self._perturb_order(base_order)
            random_seed = self._build_seed_chromosome(state, perturbed_order, strategy="random")
            population.append(random_seed)

        return population[: self.pop_size]

    def _build_seed_chromosome(
        self,
        state: GTOAProblemState,
        order: Sequence[int],
        *,
        strategy: str,
    ) -> GTOAChromosome:
        now = float(state.now)
        node_available: Dict[str, float] = {name: self._estimate_node_available_time(name, now) for name in self.node_order}
        node_assigned_count: Dict[str, int] = {name: 0 for name in self.node_order}

        genes: List[str] = []
        for task_idx in order:
            task = state.tasks[task_idx]
            feasible = list(state.feasible_nodes_by_task.get(task_idx, []))
            chosen = self._fallback_node(feasible)

            if strategy == "cs_preferred" and self._cloud_node_name in feasible:
                chosen = str(self._cloud_node_name)
            elif strategy == "es_preferred":
                es_candidates = [name for name in feasible if name != self._cloud_node_name]
                if es_candidates:
                    chosen = es_candidates[0]
                elif self._cloud_node_name in feasible:
                    chosen = str(self._cloud_node_name)
            elif strategy == "random":
                chosen = self._fallback_node(feasible, random_pick=True)
            else:
                # min_completion heuristic
                best_finish = float("inf")
                for node_name in feasible:
                    transfer_time = self._estimate_transmission_time(task, node_name)
                    is_parallel = self._is_parallel_node(node_name)
                    projected_parallelism = 1 + int(node_assigned_count.get(node_name, 0)) if is_parallel else 1
                    compute_time = self._estimate_compute_time(task, node_name, projected_parallelism)
                    if (not math.isfinite(transfer_time)) or (not math.isfinite(compute_time)):
                        continue
                    ready_t = max(float(state.ready_time_by_task.get(task_idx, now)), now)
                    start_t = max(ready_t, now if is_parallel else node_available.get(node_name, now))
                    finish_t = start_t + transfer_time + compute_time
                    if finish_t < best_finish:
                        best_finish = finish_t
                        chosen = str(node_name)

            genes.append(str(chosen))
            node_assigned_count[chosen] = int(node_assigned_count.get(chosen, 0)) + 1
            if self._is_parallel_node(chosen):
                node_available[chosen] = max(node_available.get(chosen, now), now)
            else:
                node_available[chosen] = node_available.get(chosen, now) + self._estimate_compute_time(task, chosen, 1)

        return self.repair_chromosome(GTOAChromosome(order=list(order), offloading=genes), state)

    def _next_generation(self, population: Sequence[GTOAChromosome], state: GTOAProblemState) -> List[GTOAChromosome]:
        pop = list(population)
        pop.sort(key=lambda item: item.fitness)
        pop_size = max(2, len(pop))

        elite_count = int(math.ceil(self.elite_ratio * pop_size))
        elite_count = min(max(1, elite_count), pop_size)

        next_pop: List[GTOAChromosome] = []
        for elite in pop[:elite_count]:
            next_pop.append(GTOAChromosome(order=list(elite.order), offloading=list(elite.offloading), fitness=elite.fitness, feasible=elite.feasible))

        while len(next_pop) < pop_size:
            parent_a = self._tournament_select(pop)
            parent_b = self._tournament_select(pop)

            if self._rng.random() < self.crossover_prob:
                child_a, child_b = self._crossover(parent_a, parent_b, state)
            else:
                child_a = GTOAChromosome(order=list(parent_a.order), offloading=list(parent_a.offloading))
                child_b = GTOAChromosome(order=list(parent_b.order), offloading=list(parent_b.offloading))

            child_a = self._mutate(child_a, state)
            child_b = self._mutate(child_b, state)

            next_pop.append(child_a)
            if len(next_pop) < pop_size:
                next_pop.append(child_b)

        return next_pop[:pop_size]

    def _tournament_select(self, population: Sequence[GTOAChromosome]) -> GTOAChromosome:
        if not population:
            return GTOAChromosome(order=[], offloading=[])

        tournament_k = min(len(population), self.tournament_size)
        indices = self._rng.sample(range(len(population)), tournament_k)
        winner = min((population[idx] for idx in indices), key=lambda item: item.fitness)
        return winner

    def _crossover(
        self,
        parent_a: GTOAChromosome,
        parent_b: GTOAChromosome,
        state: GTOAProblemState,
    ) -> Tuple[GTOAChromosome, GTOAChromosome]:
        child_order_a, child_order_b = self._order_crossover(parent_a.order, parent_b.order)
        child_off_a, child_off_b = self._multi_point_crossover(parent_a.offloading, parent_b.offloading)

        child_a = self.repair_chromosome(GTOAChromosome(order=child_order_a, offloading=child_off_a), state)
        child_b = self.repair_chromosome(GTOAChromosome(order=child_order_b, offloading=child_off_b), state)
        return child_a, child_b

    def _order_crossover(self, order_a: Sequence[int], order_b: Sequence[int]) -> Tuple[List[int], List[int]]:
        n = min(len(order_a), len(order_b))
        if n <= 1:
            return list(order_a), list(order_b)

        left, right = sorted(self._rng.sample(range(n), 2))

        def make_child(p1: Sequence[int], p2: Sequence[int]) -> List[int]:
            child: List[Optional[int]] = [None] * n
            child[left : right + 1] = list(p1[left : right + 1])
            cursor = 0
            for gene in p2:
                if gene in child:
                    continue
                while cursor < n and child[cursor] is not None:
                    cursor += 1
                if cursor < n:
                    child[cursor] = int(gene)
            return [int(value) for value in child if value is not None]

        return make_child(order_a, order_b), make_child(order_b, order_a)

    def _multi_point_crossover(self, genes_a: Sequence[str], genes_b: Sequence[str]) -> Tuple[List[str], List[str]]:
        n = min(len(genes_a), len(genes_b))
        if n <= 1:
            return list(genes_a), list(genes_b)

        max_points = min(n, max(1, n // 3))
        point_count = max(1, int(max_points))
        points = sorted(self._rng.sample(range(n), point_count))

        child_a = list(genes_a)
        child_b = list(genes_b)

        flip = False
        prev = 0
        for cut in points + [n]:
            if flip:
                child_a[prev:cut] = list(genes_b[prev:cut])
                child_b[prev:cut] = list(genes_a[prev:cut])
            flip = not flip
            prev = cut

        return child_a, child_b

    def _mutate(self, chrom: GTOAChromosome, state: GTOAProblemState) -> GTOAChromosome:
        order = list(chrom.order)
        offloading = list(chrom.offloading)
        n = len(order)

        # Upper-layer mutation: random swap.
        if n > 1 and self._rng.random() < self.mutation_prob:
            i, j = self._rng.sample(range(n), 2)
            order[i], order[j] = order[j], order[i]

        # Lower-layer mutation: replace one or more positions with another feasible node.
        if n > 0 and self._rng.random() < self.mutation_prob:
            max_changes = max(1, n // 3)
            change_count = self._rng.randint(1, max_changes)
            positions = self._rng.sample(range(n), min(n, change_count))
            for pos in positions:
                task_idx = order[pos]
                feasible = list(state.feasible_nodes_by_task.get(task_idx, []))
                if not feasible:
                    continue
                current = offloading[pos] if pos < len(offloading) else None
                alternatives = [node for node in feasible if node != current]
                offloading[pos] = self._rng.choice(alternatives or feasible)

        return self.repair_chromosome(GTOAChromosome(order=order, offloading=offloading), state)

    def _fallback_chromosome(self, state: GTOAProblemState) -> GTOAChromosome:
        n = len(state.tasks)
        order = list(range(n))
        offloading = []
        for idx in order:
            feasible = state.feasible_nodes_by_task.get(idx, [])
            offloading.append(self._fallback_node(feasible, force_cloud=True))
        return GTOAChromosome(order=order, offloading=offloading, feasible=True)

    def _perturb_order(self, order: Sequence[int]) -> List[int]:
        n = len(order)
        if n <= 1:
            return list(order)
        perturbed = list(order)
        swap_count = max(1, n // 3)
        for _ in range(swap_count):
            i, j = self._rng.sample(range(n), 2)
            perturbed[i], perturbed[j] = perturbed[j], perturbed[i]
        return perturbed

    def _build_problem_state(self, tasks: Sequence[Task], candidates_list: Sequence[Sequence[str]]) -> GTOAProblemState:
        task_list = list(tasks)
        now = float(self._current_time())

        feasible_nodes_by_task: Dict[int, List[str]] = {}
        rank_by_task: Dict[int, float] = {}
        ready_time_by_task: Dict[int, float] = {}
        task_to_app_key: Dict[int, str] = {}
        app_states: Dict[str, _AppEvalState] = {}

        # Precompute per-application dependency ranks.
        app_rank_cache: Dict[str, Dict[Any, float]] = {}

        for idx, task in enumerate(task_list):
            provided_candidates = candidates_list[idx] if idx < len(candidates_list) else self.node_order
            feasible = self.build_feasible_nodes(task, provided_candidates)
            feasible_nodes_by_task[idx] = list(feasible)

            app = getattr(task, "application", None)
            app_key = self._app_key(app)
            task_to_app_key[idx] = app_key

            if app_key and app is not None:
                if app_key not in app_rank_cache:
                    app_rank_cache[app_key] = self.compute_dependency_ranks(app)
                task_node_id = task.application_node_id if task.application_node_id is not None else task.id
                rank_by_task[idx] = float(app_rank_cache[app_key].get(task_node_id, 0.0))

                if app_key not in app_states:
                    start_time = float(getattr(app, "start_time", -1.0) or -1.0)
                    if start_time < 0:
                        start_time = now
                    baseline_finish = self._application_baseline_finish(app, now)
                    deadline = self._resolve_app_deadline(app)
                    app_states[app_key] = _AppEvalState(
                        app=app,
                        start_time=float(start_time),
                        deadline=float(deadline),
                        baseline_finish=float(baseline_finish),
                    )
            else:
                rank_by_task[idx] = self._estimate_min_delay_for_task(task, feasible, now)

            ready_time_by_task[idx] = self._task_ready_time(task, now)

        return GTOAProblemState(
            tasks=task_list,
            feasible_nodes_by_task=feasible_nodes_by_task,
            rank_by_task=rank_by_task,
            ready_time_by_task=ready_time_by_task,
            task_to_app_key=task_to_app_key,
            app_states=app_states,
            now=now,
            slot_index=int(self._ctx_slot_index),
            frame_index=int(self._ctx_frame_index),
        )

    def _ready_time_from_predicted_predecessors(
        self,
        task: Task,
        finish_by_task_idx: Mapping[int, float],
        state: GTOAProblemState,
        now: float,
    ) -> float:
        app = getattr(task, "application", None)
        if app is None:
            return float(now)

        task_node_id = task.application_node_id if task.application_node_id is not None else task.id
        try:
            predecessors = list(app.get_predecessors(task_node_id))
        except Exception:
            return float(now)

        if not predecessors:
            return float(now)

        max_finish = float(now)
        for pred_node_id in predecessors:
            if self._is_special_task_id(pred_node_id):
                continue
            pred_finish = self._predicted_or_observed_finish(app, pred_node_id, finish_by_task_idx, state, now)
            max_finish = max(max_finish, float(pred_finish))
        return float(max_finish)

    def _predicted_or_observed_finish(
        self,
        app: Application,
        pred_node_id: Any,
        finish_by_task_idx: Mapping[int, float],
        state: GTOAProblemState,
        now: float,
    ) -> float:
        for idx, task in enumerate(state.tasks):
            if task.application is not app:
                continue
            node_id = task.application_node_id if task.application_node_id is not None else task.id
            if node_id == pred_node_id and idx in finish_by_task_idx:
                return float(finish_by_task_idx[idx])

        pred_task = app.tasks.get(pred_node_id)
        if pred_task is None:
            return float(now)
        finish = float(getattr(pred_task, "finish_time", -1.0) or -1.0)
        return float(now if finish < 0 else finish)

    def _deadline_penalty(
        self,
        task: Task,
        est_finish: float,
        app_state: Optional[_AppEvalState],
        now: float,
    ) -> float:
        penalty = 0.0

        task_ddl = float(getattr(task, "ddl", -1.0) or -1.0)
        if task_ddl > 0:
            response_time = float(est_finish) - float(now)
            if response_time > task_ddl:
                penalty += self.deadline_penalty * (response_time - task_ddl)

        if app_state is not None and app_state.deadline > 0:
            app_deadline_time = float(app_state.start_time + app_state.deadline)
            if est_finish > app_deadline_time:
                penalty += self.deadline_penalty * (est_finish - app_deadline_time)

        return float(max(0.0, penalty))

    def _resolve_app_deadline(self, app: Application) -> float:
        app_ddl = float(getattr(app, "ddl", -1.0) or -1.0)
        if app_ddl > 0:
            return app_ddl
        return float(self._ctx_app_deadline)

    def _application_baseline_finish(self, app: Application, now: float) -> float:
        finish = float(getattr(app, "finish_time", -1.0) or -1.0)
        if finish >= 0:
            return finish

        completed_ids = set(getattr(app, "_completed", set()))
        max_finish = float(now)
        for node_id in completed_ids:
            task = app.tasks.get(node_id)
            if task is None:
                continue
            task_finish = float(getattr(task, "finish_time", -1.0) or -1.0)
            if task_finish >= 0:
                max_finish = max(max_finish, task_finish)
        return max_finish

    def _task_ready_time(self, task: Task, now: float) -> float:
        app = getattr(task, "application", None)
        if app is None:
            return float(now)

        task_node_id = task.application_node_id if task.application_node_id is not None else task.id
        try:
            predecessors = list(app.get_predecessors(task_node_id))
        except Exception:
            return float(now)

        if not predecessors:
            return float(now)

        max_finish = float(now)
        for pred_node_id in predecessors:
            if self._is_special_task_id(pred_node_id):
                continue
            pred_task = app.tasks.get(pred_node_id)
            if pred_task is None:
                continue
            pred_finish = float(getattr(pred_task, "finish_time", -1.0) or -1.0)
            if pred_finish >= 0:
                max_finish = max(max_finish, pred_finish)
        return float(max_finish)

    def _estimate_min_delay_for_task(self, task: Task, feasible_nodes: Sequence[str], now: float) -> float:
        if not feasible_nodes:
            return self.invalid_penalty
        best = float("inf")
        for node_name in feasible_nodes:
            transfer_time = self._estimate_transmission_time(task, node_name)
            compute_time = self._estimate_compute_time(task, node_name, projected_parallelism=1)
            if not math.isfinite(transfer_time) or not math.isfinite(compute_time):
                continue
            candidate = max(0.0, transfer_time + compute_time)
            if candidate < best:
                best = candidate
        if not math.isfinite(best):
            return self.invalid_penalty
        return float(best)

    def _estimate_transmission_time(self, task: Task, dst_name: str) -> float:
        src_name = str(getattr(task, "src_name", "") or "")
        if not src_name or src_name == str(dst_name):
            return 0.0

        env = self._ctx_env
        if env is not None and hasattr(env, "estimate_task_transmission_time"):
            try:
                value = float(env.estimate_task_transmission_time(task, src_name, str(dst_name)))
                return value if math.isfinite(value) else float("inf")
            except Exception:
                return float("inf")

        bit_rate = float(getattr(task, "trans_bit_rate", 0.0) or 0.0)
        if bit_rate <= 0:
            return float("inf")
        return float(getattr(task, "task_size", 0.0) or 0.0) / bit_rate

    def _estimate_compute_time(self, task: Task, node_name: str, projected_parallelism: int) -> float:
        node = self._scenario_nodes().get(str(node_name))
        if node is None:
            return float("inf")

        workload = max(0.0, float(getattr(task, "task_size", 0.0) or 0.0) * float(getattr(task, "cycles_per_bit", 0.0) or 0.0))
        max_cpu = float(getattr(node, "max_cpu_freq", 0.0) or 0.0)
        if workload <= 0:
            return 0.0
        if max_cpu <= 0:
            return float("inf")

        if self._is_parallel_node(node_name):
            concurrency = max(1, int(projected_parallelism))
            cpu_share = max_cpu / float(concurrency)
        else:
            cpu_share = max_cpu

        cpu_share = max(cpu_share, 1.0)
        return float(workload / cpu_share)

    def _estimate_node_available_time(self, node_name: str, now: float) -> float:
        node = self._scenario_nodes().get(str(node_name))
        if node is None:
            return float(now)

        if self._is_parallel_node(node_name):
            return float(now)

        pending_tasks = self._slot_tasks_for_node(node)
        if not pending_tasks:
            return float(now)

        queue_time = 0.0
        for pending in pending_tasks:
            queue_time += self._estimate_remaining_time(pending, now)
        return float(now + queue_time)

    def _estimate_remaining_time(self, task: Task, now: float) -> float:
        cpu_freq = float(getattr(task, "cpu_freq", 0.0) or 0.0)
        total_cycles = max(0.0, float(getattr(task, "task_size", 0.0) or 0.0) * float(getattr(task, "cycles_per_bit", 0.0) or 0.0))
        if total_cycles <= 0:
            return 0.0

        start_time = float(getattr(task, "start_time", -1.0) or -1.0)
        if cpu_freq <= 0 or start_time < 0:
            return float(total_cycles / max(cpu_freq, 1.0))

        elapsed = max(0.0, float(now) - start_time)
        consumed_cycles = elapsed * cpu_freq
        remain_cycles = max(0.0, total_cycles - consumed_cycles)
        return float(remain_cycles / max(cpu_freq, 1.0))

    def _slot_tasks_for_node(self, node: Any) -> List[Task]:
        env = self._ctx_env
        if env is not None and hasattr(env, "_slot_task_set_for_node"):
            try:
                return list(env._slot_task_set_for_node(node))  # noqa: SLF001
            except Exception:
                pass
        return list(getattr(node, "active_tasks", []))

    def _is_parallel_node(self, node_name: str) -> bool:
        node = self._scenario_nodes().get(str(node_name))
        if node is None:
            return False

        if bool(getattr(node, "allow_parallel_execution", False)):
            return True

        env = self._ctx_env
        if env is not None:
            return bool(getattr(env, "parallel_cpu_execution", False))
        return False

    def _fallback_node(
        self,
        feasible_nodes: Sequence[str],
        *,
        random_pick: bool = False,
        force_cloud: bool = False,
    ) -> str:
        candidates = [str(name) for name in feasible_nodes]
        if self._cloud_node_name:
            cloud = str(self._cloud_node_name)
            if force_cloud and cloud in candidates:
                return cloud
            if cloud in candidates:
                return cloud
        if not candidates:
            return self.node_order[0]
        if random_pick:
            return self._rng.choice(candidates)
        return candidates[0]

    def _scenario_nodes(self) -> Dict[str, Any]:
        raw_nodes = self.scenario.get_nodes()
        return {str(name): node for name, node in raw_nodes.items()}

    def _resolve_cloud_node_name(self, node_order: Sequence[str]) -> Optional[str]:
        scenario_nodes = self._scenario_nodes()
        for name in node_order:
            node = scenario_nodes.get(str(name))
            if node is not None and bool(getattr(node, "is_cloud", False)):
                return str(name)
        for name, node in scenario_nodes.items():
            if bool(getattr(node, "is_cloud", False)):
                return str(name)
        return None

    def _task_service(self, task: Task) -> str:
        service = task.get_service_category() if hasattr(task, "get_service_category") else getattr(task, "service_category", "")
        return str(service) if service is not None else ""

    def _current_time(self) -> float:
        env = self._ctx_env
        if env is None:
            return 0.0
        controller = getattr(env, "controller", None)
        if controller is not None:
            return float(getattr(controller, "now", 0.0) or 0.0)
        return float(getattr(env, "now", 0.0) or 0.0)

    @staticmethod
    def _is_special_task_id(task_id: Any) -> bool:
        text = str(task_id).strip()
        tail = text.split(":")[-1]
        return tail.lower() in {"start", "exit"}

    @staticmethod
    def _app_key(app: Optional[Application]) -> str:
        if app is None:
            return ""
        app_id = getattr(app, "application_id", None)
        if app_id is not None and str(app_id):
            return str(app_id)
        return f"app@{id(app)}"
