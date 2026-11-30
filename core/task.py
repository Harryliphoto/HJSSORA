from typing import Any, Dict, List, Optional, Set, Tuple, Union, Iterable, TYPE_CHECKING
from collections import defaultdict
import json
import networkx as nx
import matplotlib.pyplot as plt
from core.utils import Data, DataFlow
from core.node import Node

if TYPE_CHECKING:
    import torch

__all__ = ["Task", "Application"]

LEGACY_SERVICE_CATEGORY_ALIASES = {
    "Image Preprocessing": "A",
    "Feature Extraction": "B",
    "Object Detection": "C",
    "Image Segmentation": "D",
    "Image Classification": "E",
    "Face Recognition": "F",
    "OCR": "G",
    "Video Analysis": "H",
    "3D Reconstruction": "I",
    "Image Enhancement": "J",
    "Entry Node": "S",
    "Exit Node": "X",
}


def normalize_service_category(value: Optional[Union[str, int]]) -> str:
    if value is None:
        return ""
    normalized = str(value).strip()
    if not normalized:
        return ""
    alias = LEGACY_SERVICE_CATEGORY_ALIASES.get(normalized)
    if alias:
        return alias
    if len(normalized) == 1 and normalized.isalpha():
        return normalized.upper()
    for char in normalized:
        if char.isalpha():
            return char.upper()
    return normalized

TaskId = Union[int, str]


class Task:
    """Task that can be placed and executed on a :class:`Node`.

    Attributes:
        id: Task ID, unique identifier.
        task_size : Size of the task in bits.
        cycles_per_bit: Number of CPU cycles per bit of task data.
        trans_bit_rate: Transmission bit rate for the task.
        ddl: Maximum tolerable time (deadline).

        cpu_freq: CPU frequency during execution (in Hz).
        task_data: Task data object to be processed.
        trans_flow: Data flow object associated with the task transmission.

        trans_time: Task transmission time. If the destination node of the task is the 
                    same as the source node, then trans_time = 0.
        wait_time: Task queuing time. If the task does not need to be queued, then 
                   wait_time = 0.
        exe_time: Task execution time at the destination node.
                  The total response time of the task = trans_time + wait_time + exe_time. 
                  Note that, currently, the return time of the task result is not considered, 
                  as the size of the task result is typically small.
        exe_energy: Energy consumed during task execution.

        src_name: Name of the source node that generates the task.
        dst: The destination Node object where the task is executed.
        dst_id: ID of the destination node.
        dst_name: Name of the destination node.
        task_name: Name of the task (for informational purposes).
        exe_cnt: Counter for task execution times.
    """

    def __init__(self, id: TaskId, task_size: int, cycles_per_bit: int, trans_bit_rate: int,
                 src_name: str, ddl: Optional[int] = -1, task_name: Optional[str] = "",
                 service_category: Optional[str] = "Default", generation_time: Optional[str] = None):
        """Initialize the Task object.

        Args:
            id: Unique identifier for the task.
            task_size: Size of the task in bits.
            cycles_per_bit: Number of CPU cycles required per bit of task data.
            trans_bit_rate: Transmission bit rate for sending the task.
            src_name: Name of the source node generating the task.
            ddl: Optional maximum tolerable time (deadline).
            task_name: Optional name for the task (for informational purposes). Defaults to "".
        """
        self.id = id
        self.task_size = task_size
        self.cycles_per_bit = cycles_per_bit
        self.trans_bit_rate = trans_bit_rate
        self.ddl = ddl
        self.service_category = normalize_service_category(service_category)
        self.generation_time = generation_time  # Task generation timestamp

        self.cpu_freq = -1  # Placeholder for the CPU frequency during execution

        # Initialize task data and transmission flow objects
        self.task_data = Data(task_size)
        self.trans_flow = DataFlow(trans_bit_rate)

        # Initialize time and energy metrics
        self.trans_time = -1
        self.wait_time = -1
        self.exe_time = -1
        self.exe_energy = -1  # Placeholder for energy consumed during execution
        # Transmission energy (J). This is accumulated during simulated transmission.
        # Note: wired transmission energy may not be modeled; wireless uses tx_power * tx_duration.
        self.trans_energy = 0.0
        self.start_time = -1  # Simulation time when task execution begins
        self.finish_time = -1  # Simulation time when task execution completes

        # Initialize node information
        self._src_name: Optional[str] = None
        self.src_name = src_name
        self.dst: Optional[Node] = None  # Destination node object
        self.dst_id: Optional[int] = None  # Destination node ID
        self.dst_name: Optional[str] = None  # Destination node name

        self.task_name = task_name
        self.exe_cnt = 0
        self._application: Optional["Application"] = None
        self._application_node_id: Optional[TaskId] = None
        # Optional: requested CPU frequency (Hz) set by resource allocation policy.
        # When provided, it will be used by Node resource reservation in parallel mode.
        self.requested_cpu_freq: Optional[float] = None
        
        # ===== Embedding storage (populated after GAT processing) =====
        self._gat_embedding: Optional["torch.Tensor"] = None
        self._embedding_valid: bool = False

    def __repr__(self) -> str:
        return f"[{self.__class__.__name__}] ({self.id})"

    @property
    def application(self) -> Optional["Application"]:
        """Return the application that owns this task (if any)."""
        return self._application

    @property
    def application_node_id(self) -> Optional[TaskId]:
        """Return the application-specific identifier for this task."""
        return self._application_node_id

    @staticmethod
    def normalize_src_name(name: Optional[str]) -> str:
        if name is None:
            return "unknown"
        sanitized = str(name).strip().replace("_", "")
        return sanitized if sanitized else "unknown"

    @property
    def src_name(self) -> str:
        return self._src_name if self._src_name is not None else "unknown"

    @src_name.setter
    def src_name(self, value: Optional[str]) -> None:
        self._src_name = self.normalize_src_name(value)

    @property
    def task_id(self) -> TaskId:
        return self.id

    @task_id.setter
    def task_id(self, value: TaskId) -> None:
        self.id = value

    # ---------- Application Attachment and Allocation ----------
    def attach_application(self, application: "Application", node_id: Optional[TaskId] = None) -> None:
        """Attach task to an application for dependency tracking."""
        self._application = application
        self._application_node_id = node_id if node_id is not None else self.task_id

    def detach_application(self) -> None:
        """Detach task from its application owner."""
        self._application = None
        self._application_node_id = None

    # ===== Embedding Access Methods =====
    @property
    def gat_embedding(self) -> "torch.Tensor":
        """Get the GAT embedding vector for this task.
        
        Returns:
            torch.Tensor: Embedding vector of shape [embedding_dim]
            
        Raises:
            RuntimeError: If embedding has not been initialized
        """
        if not self._embedding_valid or self._gat_embedding is None:
            raise RuntimeError(
                f"Task {self.id} embedding not initialized. "
                "Call Application.initialize_task_embeddings(gat_policy) first."
            )
        return self._gat_embedding
    
    def set_embedding(self, embedding: "torch.Tensor") -> None:
        """Set the GAT embedding for this task (called by Application).
        
        Args:
            embedding: torch.Tensor of shape [embedding_dim]
            
        Raises:
            TypeError: If embedding is not a torch.Tensor
        """
        try:
            import torch
            if not isinstance(embedding, torch.Tensor):
                raise TypeError(f"Embedding must be torch.Tensor, got {type(embedding)}")
        except ImportError:
            # torch not available, skip type check
            pass
        
        self._gat_embedding = embedding
        self._embedding_valid = True
    
    def clear_embedding(self) -> None:
        """Clear the embedding (used before recomputation)."""
        self._gat_embedding = None
        self._embedding_valid = False
    
    def has_embedding(self) -> bool:
        """Check if embedding has been initialized.
        
        Returns:
            bool: True if embedding is valid and accessible
        """
        return self._embedding_valid and self._gat_embedding is not None

    def allocate(self, now: int, node: Optional[Node] = None, pre_allocate: bool = False) -> None:
        """Allocate the task to a node.

        Args:
            now: The current simulation time.
            node: The destination node for allocation (if not pre-allocated).
            pre_allocate: If True, pre-allocate the task to a node without immediately allocating resources.
                          If False, allocate the task and its resources.
        """
        if pre_allocate:
            # Case 1: Pre-allocate task to a node (e.g., for buffering/queuing)
            self.wait_time = now  # Record the time when queuing begins
            self._pre_allocate_dst(node)
        else:
            application = self._application
            node_id = self._application_node_id if self._application_node_id is not None else self.id
            if application:
                unsatisfied = application.get_unsatisfied_predecessors(node_id)
                if unsatisfied:
                    raise RuntimeError(
                        f"Cannot allocate task {node_id}: unmet dependencies {sorted(unsatisfied)}."
                    )
            if node is None:
                # Case 2: Re-activate a previously pre-allocated task, ending its queuing time
                self.wait_time = now - self.wait_time
                self._post_allocate_dst()
            else:
                # Case 3: Allocate and execute task immediately without prior queuing
                self.wait_time = 0
                self._allocate_dst(node)

            # Estimated execution time based on task size and CPU frequency
            self.exe_time = (self.task_size * self.cycles_per_bit) / self.cpu_freq

    def _allocate_dst(self, dst: Node) -> None:
        """Attach the task to the destination node and allocate resources for immediate execution."""
        if self.dst is not None:
            raise ValueError(f"Cannot place {self} on {dst}: It is already placed on {self.dst}.")
        self.dst = dst
        self.dst_id = dst.id
        self.dst_name = dst.name
        self.dst._add_task(self)  # Add task to the node's task list

    def _pre_allocate_dst(self, dst: Node) -> None:
        """Pre-allocate the task to the destination node without immediately allocating resources.
        Used for tasks that will be queued or buffered on the node.
        """
        if self.dst is not None:
            raise ValueError(f"Cannot place {self} on {dst}: It is already placed on {self.dst}.")
        self.dst = dst
        self.dst_id = dst.id
        self.dst_name = dst.name

    def _post_allocate_dst(self) -> None:
        """Allocate resources to a previously pre-allocated (local-waiting) task after it finishes queuing."""
        self.dst._add_task(self)  # Add task to the node's task list

    def deallocate(self) -> None:
        """Deallocate the task from the node and free resources."""
        if self.dst is None:
            raise ValueError(f"{self} is not placed on any node.")
        self.dst._remove_task(self)  # Remove task from the node's task list
        self.dst = None
        self.dst_id = None
        self.dst_name = None

        self.exe_cnt += 1

        if self._application and self._application_node_id is not None:
            self._application.mark_task_completed(self._application_node_id)

    # ---------- Service Category Management ----------
    def get_service_category(self) -> str:
        """Get the service category of the task.

        Returns:
            str: The service category of the task.
        """
        return self.service_category

    def set_service_category(self, category: str) -> None:
        """Set the service category of the task.

        Args:
            category: The new service category to set.
        """
        self.service_category = category

    def is_category(self, category: str) -> bool:
        """Check if the task belongs to a specific service category.

        Args:
            category: The service category to check against.

        Returns:
            bool: True if the task belongs to the specified category, False otherwise.
        """
        return self.service_category == category


class Application:
    """Collection of tasks with DAG-modeled dependencies."""

    def __init__(self, application_id: TaskId, ddl: Optional[int] = None, metadata: Optional[Dict[str, Any]] = None):
        self.application_id: TaskId = self._normalize_task_id(application_id)
        self.ddl: Optional[int] = ddl
        self.metadata: Dict[str, Any] = dict(metadata) if metadata else {}
        self.tasks: Dict[TaskId, Task] = {}
        self.graph: nx.DiGraph = nx.DiGraph()
        self._edge_set: Set[Tuple[TaskId, TaskId]] = set()
        self._completed: Set[TaskId] = set()
        self.start_time: float = self._parse_time(self.metadata.get("generation_time"))
        self.finish_time: float = -1
        self.total_energy: float = 0.0
        self.energy_timeline: Dict[int, float] = defaultdict(float)
        
        # ===== Feature Matrix Management =====
        self.task_feature_matrix: Optional["torch.Tensor"] = None    # [num_tasks, feature_dim]
        self.edge_index: Optional["torch.Tensor"] = None              # [2, num_edges]
        self.task_id_to_index: Dict[TaskId, int] = {}               # Task ID → matrix row index
        self.feature_config: Dict[str, Any] = {}                     # Feature metadata
        
        # ===== Task Embeddings (populated after GAT processing) =====
        self.task_embeddings: Dict[TaskId, "torch.Tensor"] = {}      # Task ID → embedding vector
        self.embedding_config: Dict[str, Any] = {}                   # Embedding metadata

    @staticmethod
    def _normalize_task_id(raw_id: Any) -> TaskId:
        """Normalize task identifiers for consistent usage."""
        if isinstance(raw_id, str):
            stripped = raw_id.strip()
            lowered = stripped.lower()
            if lowered == "start":
                return "Start"
            if lowered == "exit":
                return "Exit"
            if stripped.isdigit():
                try:
                    return int(stripped)
                except ValueError:
                    return stripped
            try:
                return int(stripped)
            except ValueError:
                return stripped
        return raw_id

    @staticmethod
    def _parse_time(value: Optional[Any]) -> float:
        """Parse a numeric simulation time from various representations."""
        if value is None:
            return -1
        if isinstance(value, (int, float)):
            return float(value)
        try:
            return float(str(value).strip())
        except (TypeError, ValueError):
            return -1

    def add_task(self, task: Task, task_key: Optional[TaskId] = None) -> None:
        """Attach a task to the application."""
        node_id = self._normalize_task_id(task_key if task_key is not None else task.task_id)
        if node_id in self.tasks:
            raise ValueError(f"Task with id '{node_id}' already exists in application {self.application_id}.")
        self.tasks[node_id] = task
        self.graph.add_node(node_id, task=task)
        task.attach_application(self, node_id=node_id)
        if node_id in self._completed:
            self._completed.remove(node_id)
        if self.start_time < 0:
            self.start_time = self._parse_time(task.generation_time)

    def remove_task(self, task_id: TaskId) -> Task:
        """Remove task and associated dependencies."""
        node_id = self._normalize_task_id(task_id)
        if node_id not in self.tasks:
            raise KeyError(f"Task '{node_id}' not found in application {self.application_id}.")
        task = self.tasks.pop(node_id)
        task.detach_application()
        if self.graph.has_node(node_id):
            self.graph.remove_node(node_id)
        self._edge_set = {edge for edge in self._edge_set if node_id not in edge}
        self._completed.discard(node_id)
        self._recalculate_finish_time()
        return task

    def add_dependency(self, predecessor: TaskId, successor: TaskId) -> None:
        """Add a dependency edge with DAG validation."""
        pred_id = self._normalize_task_id(predecessor)
        succ_id = self._normalize_task_id(successor)
        if pred_id not in self.tasks or succ_id not in self.tasks:
            raise KeyError("Both predecessor and successor must exist before adding a dependency.")
        self.graph.add_edge(pred_id, succ_id)
        if not nx.is_directed_acyclic_graph(self.graph):
            self.graph.remove_edge(pred_id, succ_id)
            raise ValueError(f"Adding dependency ({pred_id} -> {succ_id}) introduces a cycle.")
        self._edge_set.add((pred_id, succ_id))

    def validate_dag(self, raise_on_error: bool = True) -> bool:
        """Validate DAG structure and optionally raise on failure."""
        missing_nodes = set(self.tasks) - set(self.graph.nodes)
        if missing_nodes:
            if raise_on_error:
                raise ValueError(f"Graph is missing nodes: {missing_nodes}")
            return False
        if not nx.is_directed_acyclic_graph(self.graph):
            if raise_on_error:
                raise ValueError("Application graph must be a DAG.")
            return False
        return True

    def recompute_features(self) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """
        Compute and store task feature matrix and edge index for GAT processing.
        
        This extracts all tasks' features from the DAG and creates PyTorch tensors
        suitable for GAT embedding generation. Currently supports 2D basic features:
        [task_size_normalized, cycles_per_bit_normalized]
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (feature_matrix, edge_index)
            
        Raises:
            ValueError: If DAG is invalid or has no tasks
        """
        import torch
        from core.GlobalParameter import GlobalParameter
        
        # Validate DAG
        self.validate_dag(raise_on_error=True)
        
        if not self.tasks:
            raise ValueError("Cannot compute features for empty DAG")
        
        # Get topological ordering for consistent feature matrix
        task_ids = self.topological_sort()
        # Filter out special nodes (Start, Exit) if present
        real_task_ids = [tid for tid in task_ids if not (isinstance(tid, str) and tid.lower() in {'start', 'exit'})]
        
        if not real_task_ids:
            raise ValueError("No regular tasks found (only Start/Exit nodes)")
        
        # Build mapping: task_id → matrix row index
        self.task_id_to_index = {task_id: idx for idx, task_id in enumerate(real_task_ids)}
        num_tasks = len(real_task_ids)
        
        # Determine feature dimension
        feature_dim = GlobalParameter.TaskFeature_Dim_Basic
        feature_names = ['task_size_norm', 'cycles_norm']
        
        # Compute normalization factors
        task_sizes = [self.tasks[tid].task_size for tid in real_task_ids]
        cycles_per_bits = [self.tasks[tid].cycles_per_bit for tid in real_task_ids]
        
        max_task_size = max(task_sizes) if task_sizes else 1.0
        max_cycles = max(cycles_per_bits) if cycles_per_bits else 1.0
        
        # Create feature matrix
        X = torch.zeros(num_tasks, feature_dim, dtype=torch.float32)
        
        for idx, task_id in enumerate(real_task_ids):
            task = self.tasks[task_id]
            
            # Basic features
            X[idx, 0] = task.task_size / max_task_size if max_task_size > 0 else 0.0
            X[idx, 1] = task.cycles_per_bit / max_cycles if max_cycles > 0 else 0.0
        
        # Create edge index from DAG edges
        edges = []
        for src_id, dst_id in self.graph.edges():
            # Skip edges involving special nodes
            if (isinstance(src_id, str) and src_id.lower() in {'start', 'exit'}) or \
               (isinstance(dst_id, str) and dst_id.lower() in {'start', 'exit'}):
                continue
            if src_id in self.task_id_to_index and dst_id in self.task_id_to_index:
                src_idx = self.task_id_to_index[src_id]
                dst_idx = self.task_id_to_index[dst_id]
                edges.append([src_idx, dst_idx])
        
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        
        # Store feature matrix and configuration
        self.task_feature_matrix = X
        self.edge_index = edge_index
        self.feature_config = {
            'feature_dim': feature_dim,
            'feature_names': feature_names,
            'num_tasks': num_tasks,
            'num_edges': edge_index.shape[1],
            'normalization_factors': {
                'max_task_size': float(max_task_size),
                'max_cycles_per_bit': float(max_cycles),
            }
        }
        
        return X, edge_index
    
    def get_feature_matrix(self) -> "torch.Tensor":
        """
        Get the task feature matrix.
        
        Returns:
            torch.Tensor: Feature matrix of shape [num_tasks, feature_dim]
            
        Raises:
            RuntimeError: If feature matrix has not been computed
        """
        if self.task_feature_matrix is None:
            raise RuntimeError(
                "Feature matrix not computed. Call recompute_features() first."
            )
        return self.task_feature_matrix
    
    def get_edge_index(self) -> "torch.Tensor":
        """
        Get the edge index tensor.
        
        Returns:
            torch.Tensor: Edge index of shape [2, num_edges]
            
        Raises:
            RuntimeError: If edge index has not been computed
        """
        if self.edge_index is None:
            raise RuntimeError(
                "Edge index not computed. Call recompute_features() first."
            )
        return self.edge_index
    
    def get_feature_config(self) -> Dict[str, Any]:
        """Get feature matrix configuration and metadata."""
        return dict(self.feature_config) if self.feature_config else {}
    
    def initialize_task_embeddings(self, gat_policy, device: str = 'cpu') -> Tuple[int, int, bool]:
        """
        Initialize task embeddings using a pre-trained GAT policy.
        
        This method calls the GAT encoder on the feature matrix and edge index,
        then stores the resulting embeddings in each Task object.
        
        Args:
            gat_policy: GATPolicy instance with a trained encoder
            device: Device to use for computation ('cpu' or 'cuda')
            
        Returns:
            Tuple[num_embedded, embedding_dim, success]: (number of tasks embedded, 
                                                          embedding dimension, success flag)
        
        Raises:
            RuntimeError: If feature matrix has not been computed
        """
        import torch
        
        # Check that features are computed
        if self.task_feature_matrix is None or self.edge_index is None:
            raise RuntimeError(
                "Feature matrix not computed. Call recompute_features() first."
            )
        
        # Convert to device
        X = self.task_feature_matrix.to(device)

        # Build a reversed graph copy for embedding generation
        reversed_graph = self.graph.reverse(copy=True)
        reversed_edges = []
        for src_id, dst_id in reversed_graph.edges():
            if (isinstance(src_id, str) and src_id.lower() in {'start', 'exit'}) or \
               (isinstance(dst_id, str) and dst_id.lower() in {'start', 'exit'}):
                continue
            if src_id in self.task_id_to_index and dst_id in self.task_id_to_index:
                src_idx = self.task_id_to_index[src_id]
                dst_idx = self.task_id_to_index[dst_id]
                reversed_edges.append([src_idx, dst_idx])

        if reversed_edges:
            edge_index = torch.tensor(reversed_edges, dtype=torch.long).t().contiguous().to(device)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long).to(device)
        
        # Generate embeddings using GAT policy
        embeddings_tensor = gat_policy.generate_embeddings(X, edge_index)  # [num_tasks, embedding_dim]
        embedding_dim = embeddings_tensor.shape[1]
        
        # Map embeddings back to task IDs and store in Task objects
        self.task_embeddings.clear()
        index_to_task_id = {idx: task_id for task_id, idx in self.task_id_to_index.items()}
        
        for idx, task_id in index_to_task_id.items():
            if task_id in self.tasks:
                embedding = embeddings_tensor[idx].cpu()
                self.tasks[task_id].set_embedding(embedding)
                self.task_embeddings[task_id] = embedding
        
        # Store embedding configuration
        self.embedding_config = {
            'embedding_dim': embedding_dim,
            'num_embedded': len(self.task_embeddings),
            'gat_model_class': gat_policy.__class__.__name__,
            'device': device,
        }
        
        return len(self.task_embeddings), embedding_dim, True
    
    def get_task_embedding(self, task_id: TaskId) -> "torch.Tensor":
        """
        Get the embedding vector for a specific task.
        
        Args:
            task_id: Task identifier
            
        Returns:
            torch.Tensor: Embedding vector
            
        Raises:
            KeyError: If task not found
            RuntimeError: If embedding not initialized
        """
        normalized_id = self._normalize_task_id(task_id)
        if normalized_id not in self.task_embeddings:
            raise RuntimeError(
                f"Embedding for task {task_id} not found. "
                "Call initialize_task_embeddings() first."
            )
        return self.task_embeddings[normalized_id]
    
    def clear_task_embeddings(self) -> None:
        """Clear all task embeddings (e.g., for recomputation)."""
        for task in self.tasks.values():
            task.clear_embedding()
        self.task_embeddings.clear()
        self.embedding_config.clear()
    
    def print_feature_statistics(self) -> None:
        """Print statistics about the feature matrix."""
        if self.task_feature_matrix is None:
            print("Feature matrix not computed. Call recompute_features() first.")
            return
        
        X = self.task_feature_matrix
        config = self.feature_config
        
        print(f"\n{'='*70}")
        print(f"FEATURE MATRIX STATISTICS")
        print(f"{'='*70}")
        print(f"Feature Type: {config.get('feature_type', 'N/A')}")
        print(f"Feature Dimension: {config.get('feature_dim', 'N/A')}")
        print(f"Feature Names: {config.get('feature_names', [])}")
        print(f"Number of Tasks: {config.get('num_tasks', 'N/A')}")
        print(f"Number of Edges: {config.get('num_edges', 'N/A')}")
        
        print(f"\nFeature Statistics:")
        print(f"{'Feature':<20} {'Mean':<12} {'Std':<12} {'Min':<12} {'Max':<12}")
        print(f"{'-'*70}")
        
        feature_names = config.get('feature_names', [f'Feature_{i}' for i in range(X.shape[1])])
        for i, name in enumerate(feature_names[:X.shape[1]]):
            col = X[:, i]
            mean = col.mean().item()
            std = col.std().item()
            min_val = col.min().item()
            max_val = col.max().item()
            print(f"{name:<20} {mean:<12.4f} {std:<12.4f} {min_val:<12.4f} {max_val:<12.4f}")
        print()

    def topological_sort(self) -> List[TaskId]:
        """Return tasks ordered topologically."""
        self.validate_dag()
        return list(nx.topological_sort(self.graph))

    def get_predecessors(self, task_id: TaskId) -> List[TaskId]:
        """List immediate predecessors for the specified task."""
        node_id = self._normalize_task_id(task_id)
        if node_id not in self.graph:
            raise KeyError(f"Task '{node_id}' not found.")
        return list(self.graph.predecessors(node_id))

    def get_successors(self, task_id: TaskId) -> List[TaskId]:
        """List immediate successors for the specified task."""
        node_id = self._normalize_task_id(task_id)
        if node_id not in self.graph:
            raise KeyError(f"Task '{node_id}' not found.")
        return list(self.graph.successors(node_id))

    def get_unsatisfied_predecessors(self, task_id: TaskId) -> List[TaskId]:
        """Return predecessors that have not yet completed."""
        node_id = self._normalize_task_id(task_id)
        if node_id not in self.graph:
            raise KeyError(f"Task '{node_id}' not found.")
        unsatisfied = [
            pred for pred in self.graph.predecessors(node_id)
            if pred not in self._completed
        ]
        return unsatisfied

    def dependencies_satisfied(self, task_id: TaskId) -> bool:
        """Check whether all dependencies have completed for the task."""
        return len(self.get_unsatisfied_predecessors(task_id)) == 0

    def get_ready_task_ids(
        self,
        exclude: Optional[Iterable[TaskId]] = None,
        include_special: bool = False,
    ) -> List[TaskId]:
        """
        Return task identifiers whose dependencies are satisfied and not yet completed.

        Args:
            exclude: Optional iterable of task identifiers to ignore (e.g., already scheduled).
            include_special: Whether to include Start/Exit sentinel nodes.

        Returns:
            List of task identifiers ready for execution.
        """
        excluded = {
            self._normalize_task_id(task_id) for task_id in (exclude or [])
        }
        ready: List[TaskId] = []
        for node_id in self.tasks.keys():
            normalized = self._normalize_task_id(node_id)
            if not include_special and isinstance(normalized, str) and normalized.lower() in {"start", "exit"}:
                continue
            if normalized in self._completed or normalized in excluded:
                continue
            if self.dependencies_satisfied(normalized):
                ready.append(normalized)
        return ready

    def get_ready_tasks(
        self,
        exclude: Optional[Iterable[TaskId]] = None,
        include_special: bool = False,
    ) -> List[Task]:
        """
        Return Task objects whose dependencies are satisfied and not yet completed.

        Args:
            exclude: Optional iterable of task identifiers to ignore.
            include_special: Whether to include Start/Exit sentinel nodes.

        Returns:
            List of ready Task objects.
        """
        ready_ids = self.get_ready_task_ids(exclude=exclude, include_special=include_special)
        return [self.tasks[task_id] for task_id in ready_ids]

    def mark_task_completed(self, task_id: TaskId) -> None:
        """Mark a task as completed."""
        node_id = self._normalize_task_id(task_id)
        if node_id in self.tasks:
            self._completed.add(node_id)
            task = self.tasks[node_id]
            if self.start_time == -1 and task.start_time >= 0:
                self.start_time = task.start_time
            if task.finish_time >= 0:
                self.finish_time = max(self.finish_time, task.finish_time)

    def reset_task_completion(self, task_id: Optional[TaskId] = None) -> None:
        """Reset completion state for one or all tasks."""
        if task_id is None:
            self._completed.clear()
            self.finish_time = -1
            self.start_time = self._parse_time(self.metadata.get("generation_time"))
            self.total_energy = 0.0
            self.energy_timeline.clear()
        else:
            node_id = self._normalize_task_id(task_id)
            self._completed.discard(node_id)
            self._recalculate_finish_time()

    @property
    def edge_set(self) -> Set[Tuple[TaskId, TaskId]]:
        """Return a copy of the dependency edge set."""
        return set(self._edge_set)

    def _recalculate_finish_time(self) -> None:
        """Recompute application finish time from completed tasks."""
        if not self._completed:
            self.finish_time = -1
            return
        max_finish = -1
        for node_id in self._completed:
            task = self.tasks.get(node_id)
            if task and task.finish_time >= 0:
                if task.finish_time > max_finish:
                    max_finish = task.finish_time
        self.finish_time = max_finish

    def record_energy(self, slot_index: int, energy: float) -> None:
        """Accumulate energy consumption for completed tasks."""
        if slot_index < 0 or energy <= 0:
            return
        self.total_energy += energy
        self.energy_timeline[slot_index] = self.total_energy

    # ---------- Serialization / Deserialization ----------
    def to_dict(self) -> Dict[str, Any]:
        """Serialize application to a JSON-compatible dictionary."""
        serialized_tasks = {}
        for node_id, task in self.tasks.items():
            serialized_tasks[str(node_id)] = {
                "task_id": task.task_id,
                "task_size": task.task_size,
                "cycles_per_bit": task.cycles_per_bit,
                "trans_bit_rate": task.trans_bit_rate,
                "src_name": task.src_name,
                "task_name": task.task_name,
                "service_category": task.service_category,
                "generation_time": task.generation_time,
            }
        data = {
            "application_id": self.application_id,
            "ddl": self.ddl,
            "edges": [list(edge) for edge in self.graph.edges()],
            "tasks": serialized_tasks,
            "metadata": self.metadata,
            "start_time": self.start_time,
            "finish_time": self.finish_time,
        }
        return data

    def to_json(self, filepath: str, indent: int = 2) -> None:
        """Persist application definition to a JSON file."""
        with open(filepath, "w", encoding="utf-8") as fp:
            json.dump(self.to_dict(), fp, indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Application":
        """Construct application from dictionary representation."""
        application_id =  data.get("dag_id") or data.get("application_id") or data.get("id")
        if application_id is None:
            raise ValueError("Application data must contain an 'application_id' or equivalent identifier.")
        ddl = data.get("ddl") or data.get("application_ddl")
        metadata = data.get("metadata", {})
        app = cls(application_id=application_id, ddl=ddl, metadata=metadata)
        app.start_time = app._parse_time(data.get("start_time", metadata.get("generation_time")))
        app.finish_time = app._parse_time(data.get("finish_time"))

        tasks_data = data.get("tasks", {})
        for key, task_info in tasks_data.items():
            node_id = cls._normalize_task_id(key)
            task_id = task_info.get("task_id", node_id)
            task_id = cls._normalize_task_id(task_id)
            task = Task(
                id=task_id,
                task_size=task_info.get("task_size", 0),
                cycles_per_bit=task_info.get("cycles_per_bit", 0),
                trans_bit_rate=task_info.get("trans_bit_rate", 0),
                src_name=task_info.get("src_name", ""),
                ddl=task_info.get("ddl", -1),
                task_name=task_info.get("task_name", ""),
                service_category=task_info.get("service_category", "Default"),
                generation_time=task_info.get("generation_time"),
            )
            app.add_task(task, task_key=node_id)

        for edge in data.get("edges", []):
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise ValueError(f"Invalid edge format: {edge}")
            pred = cls._normalize_task_id(edge[0])
            succ = cls._normalize_task_id(edge[1])
            app.add_dependency(pred, succ)

        # Loading from DAG generator artifacts might include predecessors outside tasks list (e.g., 'Start').
        if "node_attributes" in data:
            app.metadata.setdefault("node_attributes", data["node_attributes"])
        if "position" in data:
            app.metadata.setdefault("position", data["position"])
        if "generation_time" in data:
            app.metadata.setdefault("generation_time", data["generation_time"])
        if "config_snapshot" in data:
            app.metadata.setdefault("config_snapshot", data["config_snapshot"])

        app.validate_dag()
        return app

    @classmethod
    def from_json(cls, filepath: str, 
                  auto_initialize: bool = True,
                  gat_policy = None,
                  device: str = 'cpu') -> "Application":
        """
        Load application definition from JSON file.
        
        Args:
            filepath: Path to JSON file
            auto_initialize: If True, automatically compute features and initialize embeddings
            gat_policy: GATPolicy instance for embedding initialization. If None and auto_initialize=True,
                       will attempt to load pre-trained GAT policy
            device: Device for embedding computation ('cpu' or 'cuda')
            
        Returns:
            Application instance with initialized features and embeddings (if auto_initialize=True)
        """
        with open(filepath, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        app = cls.from_dict(data)
        
        # Auto-initialize features and embeddings if requested
        if auto_initialize:
            # Step 1: Compute feature matrix
            try:
                app.recompute_features()
            except Exception as e:
                print(f"Warning: Failed to recompute features: {e}")
            
            # Step 2: Initialize task embeddings
            if gat_policy is None:
                # Try to load pre-trained GAT policy
                try:
                    from pathlib import Path
                    from core.GlobalParameter import GlobalParameter
                    
                    # Create GAT policy with pre-trained encoder if available
                    possible_paths = [
                        Path('gat_encoder.pt'),
                        Path('examples/Model/gat_encoder.pt'),
                    ]
                    
                    encoder_path = None
                    for path in possible_paths:
                        if path.exists():
                            encoder_path = path
                            break
                    
                    if encoder_path:
                        from policies.gat_policy import GATPolicy
                        gat_policy = GATPolicy(encoder_path=str(encoder_path))
                except Exception as e:
                    pass  # Silently skip if GAT policy not available
            
            # Initialize embeddings if we have a policy
            if gat_policy is not None:
                try:
                    app.initialize_task_embeddings(gat_policy=gat_policy, device=device)
                except Exception as e:
                    print(f"Warning: Failed to initialize embeddings: {e}")
        
        return app

# ---------- Service Dependency Graph ----------

    def build_service_dependency_graph(self) -> nx.DiGraph:
        """Build a service-level dependency graph from the task DAG.

        - Maps each task to its service category.
        - Filters out Start/Exit nodes so they do not appear in the service graph.
        - Adds edges only when predecessors and successors belong to different services.
        """
        def is_start_or_exit(service: str) -> bool:
            normalized = (service or "").strip().lower()
            return normalized in {"s", "x", "start", "exit"}

        service_dependency_graph = nx.DiGraph()
        task_service_map: Dict[TaskId, str] = {}

        for task_id, task in self.tasks.items():
            task_service = task.get_service_category()
            if is_start_or_exit(task_service):
                continue  # skip Start/Exit nodes

            task_service_map[task_id] = task_service
            if task_service not in service_dependency_graph:
                service_dependency_graph.add_node(task_service)

            predecessors = self.get_predecessors(task_id)
            for pred_id in predecessors:
                pred_task = self.tasks.get(pred_id)
                if pred_task is None:
                    continue
                pred_service = pred_task.get_service_category()
                if is_start_or_exit(pred_service):
                    continue
                if pred_service != task_service and not service_dependency_graph.has_edge(pred_service, task_service):
                    service_dependency_graph.add_edge(pred_service, task_service)

        service_dependency_graph.graph["task_to_service"] = task_service_map
        return service_dependency_graph
