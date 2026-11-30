"""
State Encoding Module for Node Status Extraction and Transformer-based Encoding

This module provides utilities to extract and encode node state features
for reinforcement learning-based task offloading decisions.

The state encoding is designed to be task-independent and captures three key
dimensions of node status:
  1. buffer_utilization: Buffer load representation
  2. cpu_capacity_indicator: Relative computing capacity
  3. exact_queue_time: Estimated queue waiting time

These features are then projected to a unified d-dimensional space via MLPs,
and combined with task embeddings for Transformer-based policy learning.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING
from core.node import Node
from core.infrastructure import Infrastructure
from core.GlobalParameter import GlobalParameter

if TYPE_CHECKING:
    from core.task import Task, Application

__all__ = [
    "NodeStateExtractor",
    "TaskStateExtractor",
    "NodeProjectionMLP",
    "TaskProjectionMLP",
    "SubtaskProjectionMLP",
    "TransformerEncoder",
    "StateEncodingPipeline",
]


class NodeStateExtractor:
    """
    Extractor for node state features used in RL-based task offloading.
    
    This class provides methods to extract and encode node status into feature vectors
    that represent node load, computing capacity, and service deployment status.
    """

    # Feature names in order
    FEATURE_NAMES = [
        'buffer_utilization',            # [0, 1], buffer utilization ratio
        'cpu_capacity_indicator',        # [0, 1], relative computing capacity
        'exact_queue_time'               # [0, ∞), estimated queue waiting time (seconds)
    ]

    @staticmethod
    def get_node_state_features(
        node: Node,
        global_max_cpu_freq: float
    ) -> Dict[str, float]:
        """
        Extract state features for a single node (task-independent).
        
        These features represent the node's intrinsic capabilities and current load,
        independent of any specific task being offloaded.
        
        Parameters
        ----------
        node : Node
            The node object to extract features from.
        global_max_cpu_freq : float
            Maximum CPU frequency across all nodes in Hz (used for normalization).
        
        Returns
        -------
        Dict[str, float]
            Dictionary containing three features:
            - 'buffer_load_mb': float in [0, 1000+], buffer usage in MB,
              calculated as used_buffer_bits / (1024 * 1024 * 8)
            - 'cpu_capacity_indicator': float in [0, 1], normalized CPU frequency
            - 'exact_queue_time': float in [0, ∞), estimated time to clear buffer (seconds)
        
        Notes
        -----
        Feature Definitions:
        
        1. buffer_load_mb = used_buffer_bits / (1024 * 1024 * 8)
           - used_buffer_bits = max_buffer_size - free_buffer_size
           - Unit: MB (Megabytes)
           - Range: [0, 1000+] depending on buffer capacity
           - Meaning: Buffer load in megabytes, preserving full relative differences
           - Why MB: Direct interpretation, maintains 7x difference as ~7x MB difference
        
        2. cpu_capacity_indicator = node.max_cpu_freq / global_max_cpu_freq
           - Unit: dimensionless (ratio)
           - Range: [0, 1]
           - Meaning: Computing capacity relative to strongest node in network
           - Higher value = more powerful node
        
        3. exact_queue_time = Σ(task_i.task_size × task_i.cycles_per_bit) / node.max_cpu_freq
           - Unit: seconds
           - Range: [0, ∞)
           - Meaning: Time required to process all queued tasks
           - Formula: total_cycles / frequency = seconds
           - This is an exact calculation, not an estimate using average cycles_per_bit
        """
        
        # ====== Feature 1: Buffer load in MB ======
        # Calculate current buffer usage in bits
        if node.task_buffer.max_size > 0:
            used_buffer_bits = float(node.task_buffer.max_size - node.task_buffer.free_size)
        else:
            used_buffer_bits = 0.0
        
        # Convert bits to MB: 1 MB = 1024 * 1024 * 8 bits = 8388608 bits
        buffer_load_mb = used_buffer_bits / (1024.0 * 1024.0 * 8.0)

        buffer_utilization = float(used_buffer_bits / node.task_buffer.max_size)
        
        # ====== Feature 2: CPU capacity indicator ======
        # Normalize CPU frequency relative to global maximum
        cpu_capacity = (node.max_cpu_freq / global_max_cpu_freq) if global_max_cpu_freq > 0 else 0.0
        
        # ====== Feature 3: Exact queue waiting time ======
        # Traverse all tasks in buffer and sum their required CPU cycles
        total_cycles = 0.0
        for task in node.task_buffer.buffer:
            # Each task requires: task_size (bits) × cycles_per_bit (cycles/bit) = cycles
            task_cycles = float(task.task_size) * float(task.cycles_per_bit)
            total_cycles += task_cycles
        
        # Convert cycles to time: total_cycles (cycles) / max_cpu_freq (cycles/second) = seconds
        # Add small epsilon to avoid division by zero
        exact_queue_time = total_cycles / (node.max_cpu_freq + 1e-6) if node.max_cpu_freq > 0 else 0.0
        pending_tasks = len(node.task_buffer.buffer)
        return {
            'buffer_utilization': float(buffer_utilization),
            'cpu_capacity_indicator': float(cpu_capacity),
            'exact_queue_time': float(exact_queue_time),
            #'pending_tasks': int(pending_tasks),
            #'buffer_load': float(used_buffer_bits),
            #'buffer_load_mb': float(buffer_load_mb)
        }

    @staticmethod
    def get_all_nodes_state_features(
        infrastructure: Infrastructure
    ) -> Dict[str, Dict[str, float]]:
        """
        Extract state features for all nodes in the infrastructure.
        
        Parameters
        ----------
        infrastructure : Infrastructure
            The infrastructure object containing all nodes.
        
        Returns
        -------
        Dict[str, Dict[str, float]]
            Dictionary mapping node names to their feature dictionaries:
            {
                'node_name_1': {'log_buffer_load': x, 'cpu_capacity_indicator': y, ...},
                'node_name_2': {...},
                ...
            }
        """
        # Get global maximum CPU frequency for normalization
        all_nodes = infrastructure.get_nodes().values()
        global_max_cpu_freq = max(
            (node.max_cpu_freq for node in all_nodes),
            default=1.0
        )
        
        # Extract features for each node
        state_features = {}
        for node_name, node in infrastructure.get_nodes().items():
            state_features[node_name] = NodeStateExtractor.get_node_state_features(
                node=node,
                global_max_cpu_freq=global_max_cpu_freq
            )
        
        return state_features

    @staticmethod
    def get_nodes_state_matrix(
        infrastructure: Infrastructure,
        node_names: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        Convert node state features into a matrix form for neural network input.
        
        Parameters
        ----------
        infrastructure : Infrastructure
            The infrastructure object containing all nodes.
        node_names : List[str], optional
            Ordered list of node names to include in the matrix.
            If None, uses all nodes from infrastructure (order may vary).
        
        Returns
        -------
        np.ndarray
            State matrix with shape [num_nodes, 3], where:
            - Each row corresponds to a node (in order of node_names)
            - Each column corresponds to a feature (in order of FEATURE_NAMES)
            - All values are float32
        
        Notes
        -----
        The output matrix is suitable for:
        - Direct input to neural networks (requires LayerNorm/BatchNorm)
        - Creation of node embeddings through MLP projection
        
        The ordering is important: the matrix rows correspond to node indices
        in the final action selection, so consistent ordering is critical.
        """
        # Use provided node names or get all nodes from infrastructure
        if node_names is None:
            node_names = list(infrastructure.get_nodes().keys())
        
        # Extract features for all nodes
        all_features = NodeStateExtractor.get_all_nodes_state_features(infrastructure)
        
        # Build matrix: rows = nodes, columns = features
        # Maintain order according to node_names
        matrix = []
        for node_name in node_names:
            if node_name not in all_features:
                raise KeyError(f"Node '{node_name}' not found in infrastructure")
            
            node_features = all_features[node_name]
            # Extract features in the order specified by FEATURE_NAMES
            row = [
                node_features[feature_name]
                for feature_name in NodeStateExtractor.FEATURE_NAMES
            ]
            matrix.append(row)
        
        # Convert to numpy array with float32 dtype
        return np.array(matrix, dtype=np.float32)

    @staticmethod
    def get_nodes_state_matrix_with_names(
        infrastructure: Infrastructure,
        node_names: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Get state matrix along with the corresponding ordered node names.
        
        Useful when you need to maintain the correspondence between
        matrix rows and node identities.
        
        Parameters
        ----------
        infrastructure : Infrastructure
            The infrastructure object containing all nodes.
        node_names : List[str], optional
            Ordered list of node names. If None, uses all nodes from infrastructure.
        
        Returns
        -------
        Tuple[np.ndarray, List[str]]
            (state_matrix, node_names) where:
            - state_matrix: np.ndarray with shape [num_nodes, 3]
            - node_names: list of node names corresponding to matrix rows
        """
        if node_names is None:
            node_names = list(infrastructure.get_nodes().keys())
        
        state_matrix = NodeStateExtractor.get_nodes_state_matrix(
            infrastructure=infrastructure,
            node_names=node_names
        )
        
        return state_matrix, node_names

    @staticmethod
    def print_state_features(
        infrastructure: Infrastructure,
        node_names: Optional[List[str]] = None
    ) -> None:
        """
        Print formatted state features for all nodes (for debugging/visualization).
        
        Parameters
        ----------
        infrastructure : Infrastructure
            The infrastructure object containing all nodes.
        node_names : List[str], optional
            Ordered list of node names to display.
        """
        if node_names is None:
            node_names = list(infrastructure.get_nodes().keys())
        
        all_features = NodeStateExtractor.get_all_nodes_state_features(infrastructure)
        
        # Print header
        print("\n" + "="*80)
        print("Node State Features (Task-Independent)")
        print("="*80)
        print(f"{'Node Name':<20} {'buffer_utilization':<18} {'cpu_capacity':<18} {'queue_time(s)':<18} ")
        print("-"*80)
        
        # Print each node's features
        for node_name in node_names:
            if node_name not in all_features:
                continue
            
            features = all_features[node_name]
            print(
                f"{node_name:<20} "
                f"{features['buffer_utilization']:<18.4f}"
                f"{features['cpu_capacity_indicator']:<18.4f} "
                f"{features['exact_queue_time']:<18.6f}"
                # f"{features['pending_tasks：']:<5d}"
                # f"{features['buffer_load']:<18.4f}"
                # f"{features['buffer_load_mb']:<18.4f} "
            )
        
        print("="*80 + "\n")


class TaskStateExtractor:
    """Extract per-task feature vectors for Transformer-based policies.

    Current task feature definition follows GlobalParameter.TaskState_FeatureDim:
      [deadline_slack (1D), embedding (GAT or placeholder) (K D)]

    Notes
    -----
    - If a task does not have a precomputed embedding (via
      Application.initialize_task_embeddings), a zero vector is used as
      a minimal, stable placeholder.
    - deadline_slack is computed relative to the application's start_time
      when available.
    """

    @staticmethod
    def _get_deadline_slack(task: "Task", application: Optional["Application"], now: float) -> float:
        ddl = getattr(task, "ddl", -1)
        if ddl in (None, -1) and application is not None:
            ddl = getattr(application, "ddl", -1)

        if ddl in (None, -1):
            return 0.0

        app_start = 0.0
        if application is not None:
            app_start = float(getattr(application, "start_time", 0.0) or 0.0)
            if app_start < 0:
                app_start = 0.0

        elapsed = max(0.0, float(now) - app_start)
        return float(ddl) - elapsed

    @staticmethod
    def _get_task_embedding(task: "Task", embedding_dim: int) -> np.ndarray:
        # Prefer precomputed embedding if present.
        if hasattr(task, "has_embedding") and callable(getattr(task, "has_embedding")):
            try:
                if task.has_embedding():
                    emb = task.gat_embedding
                    if isinstance(emb, torch.Tensor):
                        emb_np = emb.detach().to("cpu").float().numpy().reshape(-1)
                    else:
                        emb_np = np.asarray(emb, dtype=np.float32).reshape(-1)
                    if emb_np.shape[0] == embedding_dim:
                        return emb_np.astype(np.float32, copy=False)
                    # Pad/truncate to expected size
                    out = np.zeros((embedding_dim,), dtype=np.float32)
                    n = min(embedding_dim, int(emb_np.shape[0]))
                    out[:n] = emb_np[:n]
                    return out
            except Exception:
                # Fall back to placeholder
                pass

        return np.zeros((embedding_dim,), dtype=np.float32)

    @staticmethod
    def build_task_feature_vector(
        task: "Task",
        now: float,
        application: Optional["Application"] = None,
        embedding_dim: Optional[int] = None,
    ) -> np.ndarray:
        """Build a single task feature vector of shape [1 + embedding_dim]."""
        # Local imports to avoid hard dependencies / circular imports.
        from core.GlobalParameter import GlobalParameter

        if embedding_dim is None:
            embedding_dim = int(GlobalParameter.get_gat_embedding_dim())

        deadline_slack = TaskStateExtractor._get_deadline_slack(task, application, now)
        embedding = TaskStateExtractor._get_task_embedding(task, embedding_dim)

        feat = np.zeros((1 + embedding_dim,), dtype=np.float32)
        feat[0] = float(deadline_slack)
        feat[1:] = embedding
        return feat

    @staticmethod
    def build_task_feature_matrix(
        tasks: List["Task"],
        now: float,
        applications: Optional[List[Optional["Application"]]] = None,
        embedding_dim: Optional[int] = None,
    ) -> np.ndarray:
        """Build task feature matrix of shape [num_tasks, 1 + embedding_dim]."""
        if applications is None:
            applications = [None] * len(tasks)
        if len(applications) != len(tasks):
            raise ValueError("applications must be None or have the same length as tasks")

        if not tasks:
            # Keep shape consistent with TaskState_FeatureDim
            from core.GlobalParameter import GlobalParameter
            emb_dim = int(embedding_dim if embedding_dim is not None else GlobalParameter.get_gat_embedding_dim())
            return np.zeros((0, 1 + emb_dim), dtype=np.float32)

        rows = [
            TaskStateExtractor.build_task_feature_vector(task=t, now=now, application=app, embedding_dim=embedding_dim)
            for t, app in zip(tasks, applications)
        ]
        return np.stack(rows, axis=0).astype(np.float32, copy=False)


# ============================================================================
# Projection MLPs and Transformer for State Encoding
# ============================================================================

class NodeProjectionMLP(nn.Module):
    """
    MLP for projecting node state vectors (3D) to unified embedding space (dD).
    
    Architecture:
        Input (3) → Hidden (h_hidden) → Hidden (h_hidden) → Output (d)
        with ReLU activations and optional dropout
    """
    
    def __init__(
        self,
        input_dim: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        output_dim: Optional[int] = None,
        dropout: float = 0.1,
        use_layer_norm: bool = True
    ):
        """
        Parameters
        ----------
        input_dim : int
            Input dimension (node state features = 3)
        hidden_dim : int, optional
            Hidden layer dimension. If None, uses GlobalParameter or default 64
        output_dim : int, optional
            Output embedding dimension. If None, uses GlobalParameter.GAT_HiddenDim * GAT_NumHeads or default 64
        dropout : float
            Dropout probability (default 0.1)
        use_layer_norm : bool
            Whether to apply LayerNorm at output (default True)
        """
        super().__init__()
        
        self.input_dim = input_dim or GlobalParameter.NodeState_FeatureDim
        self.hidden_dim = hidden_dim or GlobalParameter.MLP_HiddenDim 
        self.output_dim = output_dim or GlobalParameter.MLP_OutputDim
        
        # Linear layers
        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc3 = nn.Linear(self.hidden_dim, self.output_dim)
        
        # Activation and regularization
        self.activation = nn.LeakyReLU(0.1)
        self.dropout = nn.Dropout(dropout)
        self.use_layer_norm = use_layer_norm
        
        if use_layer_norm:
            self.output_norm = nn.LayerNorm(self.output_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project node state vector to embedding space.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape [batch_size, 3] or [3] (single node)
        
        Returns
        -------
        torch.Tensor
            Projected embedding of shape [batch_size, output_dim] or [output_dim]
        """
        # Handle single sample (no batch dimension)
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        # Forward pass
        h = self.activation(self.fc1(x))
        h = self.dropout(h)
        h = self.activation(self.fc2(h))
        h = self.dropout(h)
        output = self.fc3(h)
        
        if self.use_layer_norm:
            output = self.output_norm(output)
        
        # Remove batch dimension if input was single sample
        if squeeze_output:
            output = output.squeeze(0)
        
        return output


class TaskProjectionMLP(nn.Module):
    """
    MLP for projecting task features (33D) to unified embedding space (dD).
    
    Input features: [deadline_slack (1D), GAT_embedding (32D)] = 33D
    
    Architecture:
        Input (33) → Hidden (h_hidden) → Hidden (h_hidden) → Output (d)
        with ReLU activations and optional dropout
    """
    
    def __init__(
        self,
        input_dim: Optional[int] = None, 
        hidden_dim: Optional[int] = None,
        output_dim: Optional[int] = None,
        dropout: float = 0.1,
        use_layer_norm: bool = True
    ):
        """
        Parameters
        ----------
        input_dim : int
            Input dimension (deadline_slack + GAT embedding = 1 + 32 = 33)
        hidden_dim : int, optional
            Hidden layer dimension. If None, uses default 64
        output_dim : int, optional
            Output embedding dimension. Must match NodeProjectionMLP output
        dropout : float
            Dropout probability (default 0.1)
        use_layer_norm : bool
            Whether to apply LayerNorm at output (default True)
        """
        super().__init__()
        
        self.input_dim = input_dim or GlobalParameter.TaskState_FeatureDim
        self.hidden_dim = hidden_dim or GlobalParameter.MLP_HiddenDim
        self.output_dim = output_dim or GlobalParameter.MLP_OutputDim
        
        # Linear layers
        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc3 = nn.Linear(self.hidden_dim, self.output_dim)
        
        # Activation and regularization
        self.activation = nn.LeakyReLU(0.1)
        self.dropout = nn.Dropout(dropout)
        self.use_layer_norm = use_layer_norm
        
        if use_layer_norm:
            self.output_norm = nn.LayerNorm(self.output_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project task feature vector to embedding space.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape [batch_size, 33] or [33] (single task)
            Contains [deadline_slack, gat_embedding_1, ..., gat_embedding_32]
        
        Returns
        -------
        torch.Tensor
            Projected embedding of shape [batch_size, output_dim] or [output_dim]
        """
        # Handle single sample (no batch dimension)
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        # Forward pass
        h = self.activation(self.fc1(x))
        h = self.dropout(h)
        h = self.activation(self.fc2(h))
        h = self.dropout(h)
        output = self.fc3(h)
        
        if self.use_layer_norm:
            output = self.output_norm(output)
        
        # Remove batch dimension if input was single sample
        if squeeze_output:
            output = output.squeeze(0)
        
        return output


# Backwards-compatible alias (old name kept for external callers)
SubtaskProjectionMLP = TaskProjectionMLP


class TransformerEncoder(nn.Module):
    """
    Transformer Encoder for joint encoding of nodes and tasks.
    
    Takes concatenated embeddings of M nodes and N tasks, applies
    multi-head self-attention and feed-forward layers to learn their
    interactions and relationships.
    
    Input shape: [num_nodes + num_tasks, embedding_dim]
    Output shape: [num_nodes + num_tasks, embedding_dim]
    """
    
    def __init__(
        self,
        embedding_dim: Optional[int] = None,
        num_heads: Optional[int] = None,
        num_layers: int = 2,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        activation: str = "relu"
    ):
        """
        Parameters
        ----------
        embedding_dim : int, optional
            Embedding dimension (input/output). If None, uses GlobalParameter
        num_heads : int, optional
            Number of attention heads. If None, uses GlobalParameter
        num_layers : int
            Number of transformer encoder layers (default 2)
        hidden_dim : int, optional
            Feed-forward hidden dimension. If None, uses 4 * embedding_dim
        dropout : float
            Dropout probability (default 0.1)
        activation : str
            Activation function in feed-forward ('relu' or 'gelu', default 'relu')
        """
        super().__init__()
        
        # Get dimensions from GlobalParameter if available
        self.embedding_dim = embedding_dim or (
            GlobalParameter.GAT_HiddenDim * GlobalParameter.GAT_NumHeads
            if hasattr(GlobalParameter, 'GAT_HiddenDim') else 64
        )
        
        self.num_heads = num_heads or (
            GlobalParameter.GAT_NumHeads 
            if hasattr(GlobalParameter, 'GAT_NumHeads') else 4
        )
        
        self.hidden_dim = hidden_dim or (4 * self.embedding_dim)
        self.num_layers = num_layers
        
        # Verify embedding dimension is divisible by num_heads
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError(
                f"embedding_dim ({self.embedding_dim}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )
        
        # Create transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim,
            nhead=self.num_heads,
            dim_feedforward=self.hidden_dim,
            dropout=dropout,
            activation=activation,
            batch_first=True,  # Input shape: [batch, seq_len, feature_dim]
            norm_first=False
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=self.num_layers,
            norm=nn.LayerNorm(self.embedding_dim)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode concatenated node and task embeddings.
        
        Parameters
        ----------
        x : torch.Tensor
            Input embeddings of shape:
            - [seq_len, embedding_dim] if 2D (no batch)
            - [batch_size, seq_len, embedding_dim] if 3D (with batch)
            where seq_len = num_nodes + num_tasks
        
        src_key_padding_mask : torch.Tensor, optional
            Padding mask of shape [batch_size, seq_len] with True for padding positions
        
        src_mask : torch.Tensor, optional
            Attention mask for preventing attention to future positions
        
        Returns
        -------
        torch.Tensor
            Encoded embeddings of same shape as input x
        """
        # Handle both 2D and 3D inputs
        if x.dim() == 2:
            x = x.unsqueeze(0)  # Add batch dimension
            squeeze_output = True
        else:
            squeeze_output = False
        
        # Apply transformer encoder
        output = self.transformer_encoder(
            x,
            src_key_padding_mask=src_key_padding_mask,
            mask=src_mask
        )
        
        # Remove batch dimension if input was 2D
        if squeeze_output:
            output = output.squeeze(0)
        
        return output


class StateEncodingPipeline(nn.Module):
    """
    Complete pipeline for encoding node and task states.
    
    Orchestrates:
    1. Node state projection (3D → dD)
    2. Task feature projection (33D → dD)
    3. Concatenation of all embeddings
    4. Transformer encoding for interaction learning
    """
    
    def __init__(
        self,
        NodeState_FeatureDim : Optional[int] = None, 
        TaskState_FeatureDim : Optional[int] = None, 
        mlp_hidden_dim: Optional[int] = None,
        transformer_input_dim: Optional[int] = None,
        transformer_hidden_dim: Optional[int] = None,
        num_transformer_heads: Optional[int] = None,
        num_transformer_layers: Optional[int] = None,
        dropout: float = 0.1,
        device: Optional[torch.device] = None
    ):
        """
        Parameters
        ----------
        embedding_dim : int, optional
            Projection and transformer embedding dimension
        mlp_hidden_dim : int, optional
            MLP hidden dimension
        num_transformer_heads : int, optional
            Transformer attention heads
        num_transformer_layers : int
            Number of transformer encoder layers (default 2)
        dropout : float
            Dropout probability (default 0.1)
        """
        super().__init__()

        self.NodeState_FeatureDim = NodeState_FeatureDim or GlobalParameter.NodeState_FeatureDim
        self.TaskState_FeatureDim = TaskState_FeatureDim or GlobalParameter.TaskState_FeatureDim
        self.input_dim = GlobalParameter.NodeState_FeatureDim
        
        self.mlp_hidden_dim = mlp_hidden_dim or GlobalParameter.MLP_HiddenDim

        self.transformer_input_dim = transformer_input_dim or GlobalParameter.MLP_OutputDim
        self.transformer_hidden_dim = transformer_hidden_dim or GlobalParameter.Transformer_HiddenDim
        self.num_transformer_heads = num_transformer_heads or GlobalParameter.Transformer_NumHeads
        self.num_transformer_layers = num_transformer_layers or GlobalParameter.Transformer_NumLayers
        
        # Components
        self.node_projector = NodeProjectionMLP(
            input_dim=self.NodeState_FeatureDim,
            hidden_dim=self.mlp_hidden_dim,
            output_dim=self.transformer_input_dim,
            dropout=dropout
        )
        
        self.task_projector = TaskProjectionMLP(
            input_dim=self.TaskState_FeatureDim,
            hidden_dim=self.mlp_hidden_dim,
            output_dim=self.transformer_input_dim,
            dropout=dropout
        )

        # Backwards-compatible alias
        self.subtask_projector = self.task_projector
        
        self.transformer = TransformerEncoder(
            embedding_dim=self.transformer_input_dim,
            num_heads=self.num_transformer_heads,
            num_layers=self.num_transformer_layers,
            hidden_dim=self.transformer_hidden_dim,
            dropout=dropout
        )

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
    
    def project_nodes(self, node_states: torch.Tensor) -> torch.Tensor:
        """
        Project M node state vectors to embeddings.
        
        Parameters
        ----------
        node_states : torch.Tensor
            Node state matrix of shape [num_nodes, 3]
        
        Returns
        -------
        torch.Tensor
            Node embeddings of shape [num_nodes, embedding_dim]
        """
        return self.node_projector(node_states)
    
    def project_tasks(self, task_features: torch.Tensor) -> torch.Tensor:
        """
        Project N task feature vectors to embeddings.
        
        Parameters
        ----------
        task_features : torch.Tensor
            Task features of shape [num_tasks, 33]
            (1D deadline_slack + 32D GAT embedding)
        
        Returns
        -------
        torch.Tensor
            Task embeddings of shape [num_tasks, embedding_dim]
        """
        return self.task_projector(task_features)

    # Backwards-compatible wrapper
    def project_subtasks(self, subtask_features: torch.Tensor) -> torch.Tensor:
        return self.project_tasks(subtask_features)
    
    def forward(
        self,
        node_states: torch.Tensor,
        task_features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Encode nodes and tasks jointly through transformer.
        
        Parameters
        ----------
        node_states : torch.Tensor
            Node state matrix [M, 3] (M nodes × 3 features)
        
        task_features : torch.Tensor
            Task features [N, 33] (N tasks × 33 features)
        
        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing:
            - 'node_embeddings': [M, d] node embeddings
            - 'task_embeddings': [N, d] task embeddings
            - 'combined_embeddings': [M+N, d] concatenated embeddings
            - 'encoded': [M+N, d] transformer-encoded embeddings
        """
        # Project nodes and tasks
        node_embeddings = self.node_projector(node_states)  # [M, d]
        task_embeddings = self.task_projector(task_features)  # [N, d]
        
        # Concatenate all embeddings
        combined_embeddings = torch.cat([node_embeddings, task_embeddings], dim=0)  # [M+N, d]
        
        # Encode through transformer
        encoded = self.transformer(combined_embeddings)  # [M+N, d]
        
        # Prepare output
        # NOTE: keep old keys for backwards compatibility
        return {
            'node_embeddings': node_embeddings,
            'task_embeddings': task_embeddings,
            'combined_embeddings': combined_embeddings,
            'encoded': encoded,
        }

