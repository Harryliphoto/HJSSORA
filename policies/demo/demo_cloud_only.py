"""
Cloud Only Offloading Policy

This policy always offloads tasks to the cloud node, regardless of the task
or node characteristics. It serves as a baseline for comparison with other
offloading strategies.
"""

from typing import List, Optional
from core.task import Task
from core.node import Node


class CloudOnlyPolicy:
    """
    Cloud Only Offloading Policy
    
    This policy always selects the cloud node as the destination for any task.
    If no cloud node is available in the candidate list, it falls back to the
    first candidate in the list.
    
    This strategy is useful for:
    - Baseline performance comparison
    - Scenarios where offloading decisions are predetermined
    - Testing cloud resource utilization limits
    """

    def __init__(self):
        """Initialize the Cloud Only Policy."""
        pass

    def act(self, env: Optional[object] = None, task: Optional[Task] = None,
            candidates: Optional[List[str]] = None) -> str:
        """
        Select the cloud node from the candidate list.
        
        Args:
            env: The simulation environment (not used by this policy).
            task: The task to be offloaded (not used by this policy).
            candidates: List of candidate node names to choose from.
        
        Returns:
            The name of the selected cloud node, or the first candidate if no cloud node exists.
        
        Raises:
            ValueError: If the candidates list is empty.
        """
        if not candidates or len(candidates) == 0:
            raise ValueError("CloudOnlyPolicy requires at least one candidate node.")
        
        # Try to find a cloud node in the candidates
        for node_name in candidates:
            # Check if the node name suggests it's a cloud node
            if "cloud" in node_name.lower():
                return node_name
        
        # If no cloud node found, return the first candidate as fallback
        # (This shouldn't happen in normal scenarios where cloud nodes are always available)
        return candidates[0]

    def __repr__(self) -> str:
        """Return string representation of the policy."""
        return "CloudOnlyPolicy()"
