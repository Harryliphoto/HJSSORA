class GreedyPolicy:
    """A greedy policy that selects the node with minimal predicted execution time."""

    def act(self, env, task, candidates: list[str]) -> str:
        """
        Greedily choose the node that yields the lowest estimated execution time.

        Args:
            env (Env): The environment.
            task (Task): The current task to be scheduled.
            candidates (list[str]): List of candidate node names.

        Returns:
            str: The selected node name.
        """
        service_name = getattr(task, "service_category", None)
        normalized = service_name if service_name is not None else "Default"

        if not candidates:
            raise RuntimeError(f"No candidates available for service '{normalized}'.")

        def estimate_exec(node_name: str) -> float:
            node_obj = env.scenario.get_node(node_name)
            return (task.task_size * task.cycles_per_bit) / max(
                getattr(node_obj, "max_cpu_freq", 1.0), 1e-6
            )

        return min(candidates, key=estimate_exec)
