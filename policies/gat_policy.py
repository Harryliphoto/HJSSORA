"""
GAT (Graph Attention Network) Policy for Task Embedding and Importance Computation

Based on PyTorch Geometric's GATConv. Follows the pattern of dqrl_policy.py.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from typing import Tuple, Dict, Optional
from core.GlobalParameter import GlobalParameter

try:
    from torch_geometric.nn import GATConv
    from torch_geometric.data import Data
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False


class GATEncoder(nn.Module):
    """1-layer GAT Encoder using torch_geometric.nn.GATConv"""
    
    def __init__(self, in_features: int, hidden_dim: int, num_heads: int, dropout: float = 0.0):
        """
        Args:
            in_features: Input feature dimension
            hidden_dim: Embedding dimension (per head)
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        self.gat = GATConv(in_features, hidden_dim, heads=num_heads, dropout=dropout, concat=True)
        self.hidden_dim = hidden_dim * num_heads
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.activation = nn.LeakyReLU(0.1)
    
    def forward(self, X: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Args:
            X: Node features [N, in_features]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            H: Node embeddings [N, hidden_dim * num_heads]
        """
        H = self.gat(X, edge_index)
        H = self.norm(H)
        H = self.activation(H)
        return H


class GATDecoder(nn.Module):
    """1-layer GAT Decoder using torch_geometric.nn.GATConv"""
    
    def __init__(self, hidden_dim: int, out_features: int, num_heads: int, dropout: float = 0.0):
        """
        Args:
            hidden_dim: Embedding dimension
            out_features: Output feature dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        self.gat = GATConv(hidden_dim, out_features, heads=num_heads, dropout=dropout, concat=False)
    
    def forward(self, H: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Args:
            H: Node embeddings [N, hidden_dim]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            X_recon: Reconstructed features [N, out_features]
        """
        X_recon = self.gat(H, edge_index)
        return X_recon


class GATAutoEncoder(nn.Module):
    """Complete GAT Auto-Encoder using torch_geometric"""
    
    def __init__(self, in_features: int, hidden_dim: int, num_heads: int , dropout: float = 0.0):
        """
        Args:
            in_features: Input/output feature dimension
            hidden_dim: Embedding dimension (per head)
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        self.encoder = GATEncoder(in_features, hidden_dim, num_heads=num_heads, dropout=dropout)
        self.decoder = GATDecoder(hidden_dim * num_heads, in_features, num_heads=num_heads, dropout=dropout)
    
    def forward(self, X: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            X: Node features [N, in_features]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            H: Node embeddings [N, hidden_dim * num_heads]
            X_recon: Reconstructed features [N, in_features]
        """
        H = self.encoder(X, edge_index)
        X_recon = self.decoder(H, edge_index)
        return H, X_recon


class GATPolicy:
    """
    GAT-based policy for task embedding and importance computation.
    Similar structure to DQRLPolicy but for unsupervised representation learning.
    """
    
    def __init__(self, 
                 in_features: int = GlobalParameter.GAT_InputFeatureDim,
                 hidden_dim: int = GlobalParameter.GAT_HiddenDim,
                 num_heads: int = GlobalParameter.GAT_NumHeads,
                 device: torch.device = torch.device('cpu'),
                 encoder_path: Optional[str | Path] = None):
        """
        Initialize GATPolicy.
        
        Args:
            in_features: Input feature dimension
            hidden_dim: Hidden dimension per head
            num_heads: Number of attention heads
            device: Device for computation
            encoder_path: Path to pre-trained encoder. If None, creates new model.
        """
        if not TORCH_GEOMETRIC_AVAILABLE:
            raise ImportError("torch_geometric is required. Install with: pip install torch-geometric")
        
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.device = device
        
        # Initialize models
        self.autoencoder = GATAutoEncoder(
            in_features=in_features,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.0
        ).to(device)
        
        self.encoder = self.autoencoder.encoder
        
        # Load pre-trained encoder if path provided
        if encoder_path is not None:
            self.load_encoder(encoder_path)
        
        # Optimizer (for training)
        self.optimizer = optim.Adam(self.autoencoder.parameters(), lr=0.001)
    
    def load_encoder(self, encoder_path: str | Path) -> None:
        """Load pre-trained encoder weights."""
        encoder_path = Path(encoder_path)
        if not encoder_path.exists():
            raise FileNotFoundError(f"Encoder file not found: {encoder_path}")
        
        self.encoder.load_state_dict(torch.load(str(encoder_path), map_location=self.device))
        self.encoder = self.encoder.to(self.device)
        self.encoder.eval()
        print(f"[OK] Encoder loaded from: {encoder_path}")
    
    def save_encoder(self, save_path: str | Path) -> None:
        """Save encoder weights."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.encoder.state_dict(), str(save_path))
        print(f"[OK] Encoder saved to: {save_path}")
    
    def generate_embeddings(self, 
                           X: torch.Tensor, 
                           edge_index: torch.Tensor) -> torch.Tensor:
        """
        Generate embeddings for task nodes.
        
        Args:
            X: Node features [N, in_features]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            Embeddings [N, hidden_dim * num_heads]
        """
        X = X.to(self.device)
        edge_index = edge_index.to(self.device)
        
        with torch.no_grad():
            embeddings = self.encoder(X, edge_index)
        
        return embeddings.cpu()
    
    def compute_importance(self,
                          embeddings: Dict[str, torch.Tensor],
                          graph,
                          method: str = 'combined') -> Dict[str, float]:
        """
        Compute task importance scores.
        
        Args:
            embeddings: Dict mapping task IDs to embedding tensors
            graph: NetworkX graph object from Application
            method: 'embedding_norm', 'embedding_variance', 'centrality', or 'combined'
            
        Returns:
            Dict mapping task IDs to importance scores [0, 1]
        """
        if not embeddings:
            return {}
        
        scores = {}
        task_ids = list(embeddings.keys())
        
        if method in ['embedding_norm', 'combined']:
            norm_scores = {}
            for task_id, embedding in embeddings.items():
                norm_scores[task_id] = torch.norm(embedding, p=2).item()
            max_norm = max(norm_scores.values()) if norm_scores else 1
            norm_scores = {tid: norm / max_norm for tid, norm in norm_scores.items()}
        
        if method in ['embedding_variance', 'combined']:
            var_scores = {}
            for task_id, embedding in embeddings.items():
                var_scores[task_id] = embedding.var().item()
            max_var = max(var_scores.values()) if var_scores else 1
            var_scores = {tid: var / max_var for tid, var in var_scores.items()}
        
        if method in ['centrality', 'combined']:
            centrality_scores = {}
            for task_id in task_ids:
                in_deg = graph.in_degree(task_id) if task_id in graph else 0
                out_deg = graph.out_degree(task_id) if task_id in graph else 0
                centrality_scores[task_id] = in_deg + out_deg
            max_centrality = max(centrality_scores.values()) if centrality_scores else 1
            centrality_scores = {tid: cent / max(max_centrality, 1) for tid, cent in centrality_scores.items()}
        
        if method == 'embedding_norm':
            scores = norm_scores
        elif method == 'embedding_variance':
            scores = var_scores
        elif method == 'centrality':
            scores = centrality_scores
        elif method == 'combined':
            for task_id in task_ids:
                combined = (0.4 * norm_scores[task_id] + 
                           0.3 * var_scores[task_id] + 
                           0.3 * centrality_scores[task_id])
                scores[task_id] = combined
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return scores
    
    def train_mode(self):
        """Set model to training mode."""
        self.autoencoder.train()
    
    def eval_mode(self):
        """Set model to evaluation mode."""
        self.autoencoder.eval()
    
    def training_step(self,
                     X: torch.Tensor,
                     edge_index: torch.Tensor,
                     lambda_struct: float = 1.0) -> Tuple[float, float, float]:
        """
        Single training step.
        
        Args:
            X: Node features [N, in_features]
            edge_index: Edge indices [2, num_edges]
            lambda_struct: Weight for structure loss
            
        Returns:
            (total_loss, feat_loss, struct_loss)
        """
        X = X.to(self.device)
        edge_index = edge_index.to(self.device)
        
        self.optimizer.zero_grad()
        
        H, X_recon = self.autoencoder(X, edge_index)
        
        # Feature reconstruction loss
        feat_loss = torch.mean((X - X_recon) ** 2)
        
        # Structure reconstruction loss
        src, dst = edge_index
        mask = src != dst
        src = src[mask]
        dst = dst[mask]
        
        if len(src) > 0:
            h_i = H[src]
            h_j = H[dst]
            edge_scores = torch.sum(h_i * h_j, dim=1)
            sigmoid_scores = torch.sigmoid(edge_scores)
            struct_loss = -torch.mean(torch.log(sigmoid_scores + 1e-8))
        else:
            struct_loss = torch.tensor(0.0, device=self.device)
        
        total_loss = feat_loss + lambda_struct * struct_loss
        total_loss.backward()
        self.optimizer.step()
        
        return total_loss.item(), feat_loss.item(), struct_loss.item()


# Utility functions for backward compatibility

def load_pretrained_encoder(encoder_path: str | Path = None,
                           in_features: int = 2,
                           hidden_dim: int = GlobalParameter.GAT_HiddenDim,
                           num_heads: int = GlobalParameter.GAT_NumHeads,
                           device: torch.device = torch.device('cpu')) -> GATEncoder:
    """
    Load a pre-trained GAT encoder from file.
    
    Args:
        encoder_path: Path to saved encoder weights. If None, uses default.
        in_features: Input feature dimension
        hidden_dim: Hidden dimension per head
        num_heads: Number of attention heads
        device: Device to load to
        
    Returns:
        Loaded GATEncoder
    """
    if encoder_path is None:
        encoder_path = Path(__file__).parent.parent / "examples" / "Model" / 'gat_encoder.pt'
    else:
        encoder_path = Path(encoder_path)
    
    if not encoder_path.exists():
        raise FileNotFoundError(f"Encoder file not found: {encoder_path}")
    
    encoder = GATEncoder(
        in_features=in_features,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        dropout=0.0
    )
    
    encoder.load_state_dict(torch.load(str(encoder_path), map_location=device))
    encoder = encoder.to(device)
    encoder.eval()
    
    print(f"✓ Encoder loaded from: {encoder_path}")
    return encoder
