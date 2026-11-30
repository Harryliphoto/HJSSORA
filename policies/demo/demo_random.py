import random


class RandomPolicy:
    """A random policy that selects a node uniformly at random."""

    def act(self, task, candidates: list[str]) -> str:
        """
        Select a node randomly.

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

        return random.choice(candidates)
