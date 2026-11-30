
from copy import deepcopy
from math import pow
from typing import Any, Dict, List, Mapping, Optional


class GlobalParameter:
    colors = ['#254B59', '#0477BF', '#769DA6', '#BBE2F2', '#BFBFBF', '#F2E0BD', '#F2D1C9', '#F2CEC5', '#F1FAE7']

    # ============ Simulation Environment Configuration ============
    Time_slot = 0.5  # Duration of each time slot in seconds

    # Task
    Cycles_Per_bit_range = (50,100)
    Task_size = (409600, 819200)  # Task size range in bits
    DDL = (12,12)

    # Cloud_Node_defaults
    Cloud_ComputationalCapacity = 1e10      # Cloud computational capacity in HZ
    Cloud_ServiceCacheCapacity = 1e10       # Cloud service cache capacity in MB
    Cloud_ExeEnergyCoef = 1e-27             # Cloud execution energy coefficient in J/cycle

    # Node_defaults
    Radius_EDGE = 100                   # Edge node radius in meters
    BANDWIDTH_EDGE = 2e7                # Edge node total bandwidth in Hz
    ServiceCacheCapacity = 5000         # Service cache capacity in MB
    Edge_ComputationalCapacity = 1e9    # Wireless computational capacity in HZ
    MaxBufferSize = 1e15               # Max buffer size in bytes
    IdleEnergyCoef = 0.01               # Idle energy coefficient in W/HZ
    ExeEnergyCoef = 1e-27               # Execution energy coefficient in J/cycle

    # Wireless_node_defaults
    MaxTransmitPower = 23       # Wireless TransmitPower in dBm
    Radius = 100                # Wireless radius in meters

    # Wireless_channel
    PATH_LOSS_EXPONENT = 3  # Path loss exponent for wireless channel
    NoisePower = -110           # Noise power in dBm
    SubchannelBandwidth = 1e5   # Hz
    SlotDuration = 0.5          # seconds
    DefaultMaxTransmitPower = 23  # dBm
    DefaultRadius = 100.0       # meters

    # Wired_channel
    Edge_LinkBandwidth = 5e8     # Link bandwidth between ESs in bps
    Cloud_LinkBandwidth = 5e9    # Link bandwidth between cloud and ESs in bps

    # Wireless node defaults
    Wireless_MaxTransmitPower = 23          # dBm
    Wireless_Radius = 100.0                 # meters
    Wireless_ServiceCacheCapacity = 1e10

    # Service defaults
    Service_Categories = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O"]
    Service_CategoryWeights = [1.0] * 10
    Service_TaskSizeRange = [8000000, 80000000]
    Service_Sizes = {
        "A": 500,
        "B": 600,
        "C": 700,
        "D": 1000,
        "E": 550,
        "F": 620,
        "G": 710,
        "H": 840,
        "I": 940,
        "J": 520,
        "K": 610,
        "L": 720,
        "M": 880,
        "N": 960,
        "O": 530,
    }

    # Weight coefficients of task completion time and energy consumption
    OMEGA_1 = 1
    OMEGA_2 = 0

    # ============ Embedding & Feature Configuration ============
    # Node state features (from state_encoding.py)
    NodeState_FeatureDim = 3  # [buffer_load_mb, cpu_capacity_indicator, exact_queue_time]

    # Task feature matrix configuration
    TaskFeature_Dim_Basic = 2            # [task_size_norm, cycles_norm]  

    # GAT model configuration
    GAT_InputFeatureDim = 2              # Must align with TaskFeature_Dim_Basic
    GAT_HiddenDim = 8                    # Hidden dimension per head
    GAT_NumHeads = 4                     # Number of attention heads
    # GAT_EmbeddingDim = GAT_HiddenDim * GAT_NumHeads (computed dynamically)

    # Task state feature dimension after GAT embedding
    TaskState_FeatureDim = GAT_HiddenDim * GAT_NumHeads + 1            # DDL (1) + GAT embedding

    # MLP projector configuration
    MLP_HiddenDim = 128         # Hidden dimension for node and task projector MLP
    MLP_OutputDim = 64         # Output dimension for node and task projector MLP
    # Transformer encoder configuration
    Transformer_HiddenDim = 64           # Inner hidden dimension
    Transformer_NumHeads = 4             # Multi-head attention heads
    Transformer_NumLayers = 2            # Number of stacked layers

    # RL policy configuration
    RLPolicy_ValueNet_HiddenDim = 128    # Value network hidden layer
    RLPolicy_PolicyNet_HiddenDim = 128   # Policy network hidden layer

    # ---- Accessor interfaces ----
    @classmethod
    def get_cloud_node_defaults(cls) -> dict:
        """Return cloud node default parameters."""
        return {
            "Cloud_ComputationalCapacity": cls.Cloud_ComputationalCapacity,
            "Cloud_ServiceCacheCapacity": cls.Cloud_ServiceCacheCapacity,
            "Cloud_ExeEnergyCoef": cls.Cloud_ExeEnergyCoef,
        }
    @classmethod
    def get_wireless_channel(cls) -> dict:
        """Return wireless channel defaults in dict form."""
        return {
            "PathLossExponent": cls.PATH_LOSS_EXPONENT,
            "NoisePower": cls.NoisePower,
            "SubchannelBandwidth": cls.SubchannelBandwidth,
            "SlotDuration": cls.SlotDuration,
            "DefaultMaxTransmitPower": cls.DefaultMaxTransmitPower,
            "DefaultRadius": cls.DefaultRadius,
        }

    @classmethod
    def get_node_defaults(cls) -> dict:
        """Return base node default parameters."""
        return {
            "Radius_EDGE": cls.Radius_EDGE,
            "BANDWIDTH_EDGE": cls.BANDWIDTH_EDGE,
            "Edge_ComputationalCapacity": cls.Edge_ComputationalCapacity,
            "MaxBufferSize": cls.MaxBufferSize,
            "IdleEnergyCoef": cls.IdleEnergyCoef,
            "ExeEnergyCoef": cls.ExeEnergyCoef,
            "ServiceCacheCapacity": cls.ServiceCacheCapacity,
        }

    @classmethod
    def get_wireless_node_defaults(cls) -> dict:
        """Return wireless node-specific defaults."""
        return {
            "MaxTransmitPower": cls.Wireless_MaxTransmitPower,
            "Radius": cls.Wireless_Radius,
            "ServiceCacheCapacity": cls.Wireless_ServiceCacheCapacity,
        }

    @classmethod
    def get_service_defaults(cls) -> dict:
        """Return service configuration defaults."""
        return {
            "categories": deepcopy(cls.Service_Categories),
            "category_weights": deepcopy(cls.Service_CategoryWeights),
            "task_size_range": deepcopy(cls.Service_TaskSizeRange),
            "sizes": deepcopy(cls.Service_Sizes),
        }

    @classmethod
    def get_wired_channel(cls) -> dict:
        """Return wired channel defaults."""
        return {
            "Edge_LinkBandwidth": cls.Edge_LinkBandwidth,
            "Cloud_LinkBandwidth": cls.Cloud_LinkBandwidth,
        }


    # ---- Compatibility helpers matching global_config API ----
    @classmethod
    def get_config(cls) -> dict:
        """Return composed configuration dict similar to structure."""
        return {
            "wireless_channel": cls.get_wireless_channel(),
            "node_defaults": cls.get_node_defaults(),
            "wireless_node_defaults": cls.get_wireless_node_defaults(),
            "service": cls.get_service_defaults(),
        }

    @classmethod
    def get_global_section(cls, section: str, default: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Fetch a section by name with optional default."""
        cfg = cls.get_config()
        data = cfg.get(section, default or {})
        return dict(data)

    @classmethod
    def merge_with_global_section(cls, section: str, overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Merge overrides into a named section."""
        defaults = cls.get_global_section(section)
        if overrides:
            defaults.update(overrides)
        return defaults

    @staticmethod
    def dbm_to_watt(dbm: float) -> float:
        """Convert dBm to watts."""
        return pow(10.0, (dbm - 30.0) / 10.0)

    @classmethod
    def get_default_service_categories(cls) -> List[str]:
        """Return service categories as a list copy."""
        return list(cls.Service_Categories)

    @classmethod
    def get_service_sizes(cls) -> Dict[str, float]:
        """Return service size mapping with float values."""
        result: Dict[str, float] = {}
        for key, value in cls.Service_Sizes.items():
            try:
                result[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
        return result

    # ============ Embedding Configuration Methods ============

    @classmethod
    def get_task_feature_dim(cls) -> int:
        """Return task feature dimension (always 2 dimensions).
        
        Returns:
            int: Feature dimension (2 for basic features)
        """
        return cls.TaskFeature_Dim_Basic

    @classmethod
    def get_gat_embedding_dim(cls) -> int:
        """Return computed GAT embedding dimension.
        
        Formula: GAT_EmbeddingDim = GAT_HiddenDim * GAT_NumHeads
        
        Returns:
            int: Total embedding dimension (e.g., 8 * 4 = 32)
        """
        return cls.GAT_HiddenDim * cls.GAT_NumHeads

    @classmethod
    def get_gat_config(cls) -> Dict[str, int]:
        """Return GAT model configuration.
        
        Returns:
            Dict with keys: 'input_features', 'hidden_dim', 'num_heads', 'embedding_dim'
        """
        return {
            'input_features': cls.GAT_InputFeatureDim,
            'hidden_dim': cls.GAT_HiddenDim,
            'num_heads': cls.GAT_NumHeads,
            'embedding_dim': cls.get_gat_embedding_dim(),
        }

    @classmethod
    def get_transformer_input_dim(cls) -> int:
        """Return Transformer encoder input dimension.
        
        Formula: input_dim = NodeState_FeatureDim + GAT_EmbeddingDim
        Example: 3 + 32 = 35 (for default config)
        
        Returns:
            int: Input dimension for Transformer
        """
        return cls.NodeState_FeatureDim + cls.get_gat_embedding_dim()

    @classmethod
    def get_transformer_config(cls) -> Dict[str, int]:
        """Return Transformer encoder configuration.
        
        Returns:
            Dict with keys: 'input_dim', 'hidden_dim', 'num_heads', 'num_layers',
                           'node_state_dim', 'task_embedding_dim'
        """
        return {
            'input_dim': cls.get_transformer_input_dim(),
            'hidden_dim': cls.Transformer_HiddenDim,
            'num_heads': cls.Transformer_NumHeads,
            'num_layers': cls.Transformer_NumLayers,
            'node_state_dim': cls.NodeState_FeatureDim,
            'task_embedding_dim': cls.get_gat_embedding_dim(),
        }

    @classmethod
    def get_embedding_config(cls) -> Dict[str, Any]:
        """Return complete embedding and feature configuration.
        
        This is the main configuration interface for embedding-related components.
        
        Returns:
            Dict containing:
                - Feature dimensions (node_state_dim, task_feature_dim)
                - GAT config (input_dim, hidden_dim, num_heads, embedding_dim)
                - Transformer config (input_dim, hidden_dim, num_heads, num_layers)
                - RL policy config (value_net_hidden_dim, policy_net_hidden_dim)
        """
        return {
            # Feature dimensions
            'node_state_dim': cls.NodeState_FeatureDim,
            'task_feature_dim': cls.get_task_feature_dim(),
            
            # GAT configuration
            'gat_input_dim': cls.GAT_InputFeatureDim,
            'gat_hidden_dim': cls.GAT_HiddenDim,
            'gat_num_heads': cls.GAT_NumHeads,
            'gat_embedding_dim': cls.get_gat_embedding_dim(),
            
            # Transformer configuration
            'transformer_input_dim': cls.get_transformer_input_dim(),
            'transformer_hidden_dim': cls.Transformer_HiddenDim,
            'transformer_num_heads': cls.Transformer_NumHeads,
            'transformer_num_layers': cls.Transformer_NumLayers,
            
            # RL policy configuration
            'rl_value_net_hidden_dim': cls.RLPolicy_ValueNet_HiddenDim,
            'rl_policy_net_hidden_dim': cls.RLPolicy_PolicyNet_HiddenDim,
        }

    @classmethod
    def validate_embedding_config(cls) -> tuple:
        """Validate embedding configuration consistency.
        
        Checks:
            1. GAT_InputFeatureDim aligns with TaskFeature_Dim_Basic
            2. Transformer_NumHeads <= Transformer_HiddenDim
            3. NodeState_FeatureDim is correct (3)
            4. GAT embedding dimension > 0
        
        Returns:
            Tuple of (is_valid: bool, error_messages: List[str])
        """
        errors = []
        
        # Check 1: GAT_InputFeatureDim aligns with TaskFeature dimension
        expected_input_dim = cls.get_task_feature_dim()
        if cls.GAT_InputFeatureDim != expected_input_dim:
            errors.append(
                f"GAT_InputFeatureDim ({cls.GAT_InputFeatureDim}) must equal "
                f"get_task_feature_dim() ({expected_input_dim})"
            )
        
        # Check 2: GAT dimensions are positive
        if cls.GAT_HiddenDim <= 0:
            errors.append(f"GAT_HiddenDim must be positive, got {cls.GAT_HiddenDim}")
        if cls.GAT_NumHeads <= 0:
            errors.append(f"GAT_NumHeads must be positive, got {cls.GAT_NumHeads}")
        
        # Check 3: Transformer dimensions are consistent
        if cls.Transformer_NumHeads > cls.Transformer_HiddenDim:
            errors.append(
                f"Transformer_NumHeads ({cls.Transformer_NumHeads}) cannot exceed "
                f"Transformer_HiddenDim ({cls.Transformer_HiddenDim})"
            )
        if cls.Transformer_NumHeads <= 0:
            errors.append(f"Transformer_NumHeads must be positive, got {cls.Transformer_NumHeads}")
        if cls.Transformer_NumLayers <= 0:
            errors.append(f"Transformer_NumLayers must be positive, got {cls.Transformer_NumLayers}")
        
        # Check 5: NodeState dimension is correct
        if cls.NodeState_FeatureDim != 3:
            errors.append(
                f"NodeState_FeatureDim should be 3 "
                f"(buffer_load_mb, cpu_capacity_indicator, exact_queue_time), "
                f"got {cls.NodeState_FeatureDim}"
            )
        
        # Check 6: RL network hidden dimensions are positive
        if cls.RLPolicy_ValueNet_HiddenDim <= 0:
            errors.append(f"RLPolicy_ValueNet_HiddenDim must be positive, got {cls.RLPolicy_ValueNet_HiddenDim}")
        if cls.RLPolicy_PolicyNet_HiddenDim <= 0:
            errors.append(f"RLPolicy_PolicyNet_HiddenDim must be positive, got {cls.RLPolicy_PolicyNet_HiddenDim}")
        
        return len(errors) == 0, errors
