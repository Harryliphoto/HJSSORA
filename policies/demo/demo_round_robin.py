from itertools import cycle
from typing import Dict, Iterator


class RoundRobinPolicy:
    """A round-robin policy that cycles through available nodes."""

    def __init__(self):
        """Initialize the round-robin policy with provider cycles."""
        self.service_round_robin: Dict[str, Iterator[str]] = {}

    def act(self, env, task, candidates: list[str]) -> str:
        """
        Select a node using round-robin strategy.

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

        provider_cycle = self.service_round_robin.get(normalized)
        if provider_cycle is None:
            self.service_round_robin[normalized] = cycle(candidates)
            provider_cycle = self.service_round_robin[normalized]

        return next(provider_cycle)
