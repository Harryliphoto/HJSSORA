"""
Training script for GAT Auto-Encoder on real DAG graphs from RayCloudSim.

Uses RealDAGDataset to load DAG files and trains the GAT Auto-Encoder
with feature reconstruction and structure reconstruction losses.
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Tuple, List, Dict
import random
import numpy as np
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.task import Application
from policies.gat_policy import GATAutoEncoder, GATPolicy, load_pretrained_encoder, GATEncoder

try:
    from torch_geometric.data import Data
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    print("Warning: torch_geometric not installed")


# ============================================================================
# Real DAG Dataset Loader
# ============================================================================

class RealDAGDataset:
    """Load real DAG graphs from JSON files in RayCloudSim artifacts."""
    
    def __init__(self, 
                 dag_dir: str | None = None,
                 feature_dim: int = 2,
                 max_graphs: int = None,
                 seed: int = 42,
                 use_synthetic_fallback: bool = True):
        """
        Args:
            dag_dir: Directory containing DAG JSON files
            feature_dim: Feature dimension for node features
            max_graphs: Maximum number of graphs to load
            seed: Random seed
            use_synthetic_fallback: Generate synthetic DAGs if no real ones found
        """
        self.feature_dim = feature_dim
        self.seed = seed
        
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        self.graphs = []
        self.dag_files = []
        
        if dag_dir is None:
            dag_dir = Path(__file__).parent.parent / "examples" / "artifacts" / "batch_n_4_7" / "dag_data" / "json_format"
        else:
            dag_dir = Path(dag_dir)
        
        # Attempt to load real DAGs
        if dag_dir.exists():
            json_files = sorted(dag_dir.glob("*.json"))
            if json_files:
                self._load_real_dags_from_application(json_files[:max_graphs] if max_graphs else json_files)
        
        # Fallback to synthetic DAGs
        if len(self.graphs) == 0:
            print("No real DAGs found. Generating synthetic DAGs...")
            if use_synthetic_fallback:
                self._generate_synthetic_dags(20 if max_graphs is None else max_graphs)
    
    def _load_real_dags_from_application(self, json_files: List[Path]) -> None:
        """Load real DAGs from JSON files using Application.from_json()."""
        print(f"Loading {len(json_files)} real DAG graphs...")
        
        for json_file in json_files:
            try:
                app = Application.from_json(str(json_file))
                X, edge_index = self._extract_from_application(app)
                if X is not None and edge_index is not None:
                    self.graphs.append((X, edge_index))
                    self.dag_files.append(json_file.name)
            except Exception as e:
                print(f"  Warning: Failed to load {json_file.name}: {e}")
        
        print(f"  ✓ Successfully loaded {len(self.graphs)} graphs")
    
    def _extract_from_application(self, app: Application) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract node features and edge index from Application object.
        
        Args:
            app: Application object
            
        Returns:
            (X, edge_index) tuple
        """
        tasks = {
            node_id: task 
            for node_id, task in app.tasks.items() 
            if not (isinstance(node_id, str) and node_id.lower() in {"start", "exit"})
        }
        
        if not tasks:
            return None, None
        
        num_nodes = len(tasks)
        task_ids = sorted(tasks.keys(), key=lambda x: (isinstance(x, str), x))
        task_id_to_idx = {task_id: idx for idx, task_id in enumerate(task_ids)}
        
        # Collect task sizes and cycles for normalization
        task_sizes = []
        cycles_per_bits = []
        for task_id in task_ids:
            task = tasks[task_id]
            task_sizes.append(task.task_size)
            cycles_per_bits.append(task.cycles_per_bit)
        
        max_task_size = max(task_sizes) if task_sizes else 1
        max_cycles_per_bit = max(cycles_per_bits) if cycles_per_bits else 1
        
        # Extract node features
        X = torch.zeros(num_nodes, self.feature_dim, dtype=torch.float32)
        for idx, task_id in enumerate(task_ids):
            task = tasks[task_id]
            if self.feature_dim >= 1:
                X[idx, 0] = task.task_size / max_task_size
            if self.feature_dim >= 2:
                X[idx, 1] = task.cycles_per_bit / max_cycles_per_bit
        
        # Extract edges from Application graph
        edges = []
        for src_id, dst_id in app.edge_set:
            if src_id in task_id_to_idx and dst_id in task_id_to_idx:
                src_idx = task_id_to_idx[src_id]
                dst_idx = task_id_to_idx[dst_id]
                edges.append([src_idx, dst_idx])
        
        # Add self-loops
        for i in range(num_nodes):
            edges.append([i, i])
        
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        
        return X, edge_index
    
    def _generate_synthetic_dags(self, num_graphs: int) -> None:
        """Generate synthetic DAG graphs as fallback."""
        print(f"Generating {num_graphs} synthetic graphs...")
        for _ in range(num_graphs):
            num_nodes = random.randint(5, 20)
            X = torch.rand(num_nodes, self.feature_dim)
            
            edges = []
            for i in range(num_nodes):
                for j in range(i + 1, num_nodes):
                    if random.random() < 0.3:
                        edges.append([i, j])
            
            for i in range(num_nodes):
                edges.append([i, i])
            
            if edges:
                edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            else:
                edge_index = torch.zeros((2, 0), dtype=torch.long)
            
            self.graphs.append((X, edge_index))
    
    def __len__(self) -> int:
        return len(self.graphs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.graphs[idx]


# ============================================================================
# Training Functions
# ============================================================================

def train_gat_autoencoder(
    policy: GATPolicy,
    dataset: RealDAGDataset,
    num_epochs: int = 100,
    lambda_struct: float = 1.0
) -> Dict[str, List[float]]:
    """
    Train the GAT Auto-Encoder using GATPolicy.
    
    Args:
        policy: GATPolicy instance
        dataset: RealDAGDataset instance
        num_epochs: Number of training epochs
        lambda_struct: Weight for structure loss
        
    Returns:
        Loss history dictionary
    """
    policy.train_mode()
    
    loss_history = {
        'total': [],
        'feat_recon': [],
        'struct_recon': []
    }
    
    print(f"Training GAT Auto-Encoder for {num_epochs} epochs...")
    print(f"Dataset: {len(dataset)} graphs, device: {policy.device}\n")
    
    for epoch in range(num_epochs):
        epoch_loss_total = 0.0
        epoch_loss_feat = 0.0
        epoch_loss_struct = 0.0
        
        for idx in range(len(dataset)):
            X, edge_index = dataset[idx]
            
            total_loss, feat_loss, struct_loss = policy.training_step(
                X, edge_index, lambda_struct=lambda_struct
            )
            
            epoch_loss_total += total_loss
            epoch_loss_feat += feat_loss
            epoch_loss_struct += struct_loss
        
        # Average over graphs
        num_graphs = len(dataset)
        epoch_loss_total /= num_graphs
        epoch_loss_feat /= num_graphs
        epoch_loss_struct /= num_graphs
        
        loss_history['total'].append(epoch_loss_total)
        loss_history['feat_recon'].append(epoch_loss_feat)
        loss_history['struct_recon'].append(epoch_loss_struct)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{num_epochs} | "
                  f"Total Loss: {epoch_loss_total:.4f} | "
                  f"Feat Loss: {epoch_loss_feat:.4f} | "
                  f"Struct Loss: {epoch_loss_struct:.4f}")
    
    print("\nTraining completed!")
    return loss_history


# ============================================================================
# Main Training Script
# ============================================================================

def main():
    """Main training script."""
    
    if not TORCH_GEOMETRIC_AVAILABLE:
        print("Error: torch_geometric is not installed")
        print("Install with: pip install torch-geometric")
        return
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Hyperparameters
    in_features = 2
    hidden_dim = 8
    num_heads = 4
    num_epochs = 50
    lambda_struct = 1.0
    
    # Create dataset
    print("Loading DAG dataset...")
    try:
        dataset = RealDAGDataset(
            feature_dim=in_features,
            max_graphs=None,
            seed=42,
            use_synthetic_fallback=True
        )
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        print("Falling back to synthetic dataset...")
        dataset = RealDAGDataset(
            feature_dim=in_features,
            max_graphs=20,
            use_synthetic_fallback=True
        )
    
    print(f"Loaded {len(dataset)} DAG graphs\n")
    
    # Create policy (GATPolicy handles model creation)
    print("Creating GAT Auto-Encoder model...")
    policy = GATPolicy(
        in_features=in_features,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        device=device
    )
    
    print(f"Model architecture:\n{policy.autoencoder}\n")
    
    # Count parameters
    total_params = sum(p.numel() for p in policy.autoencoder.parameters())
    print(f"Total parameters: {total_params}\n")
    
    # Train
    loss_history = train_gat_autoencoder(
        policy=policy,
        dataset=dataset,
        num_epochs=num_epochs,
        lambda_struct=lambda_struct
    )
    
    # Save encoder
    output_dir = Path(__file__).parent
    encoder_path = output_dir / "Model" / 'gat_encoder.pt'
    policy.save_encoder(encoder_path)
    
    # Print statistics
    print(f"\nTraining Statistics:")
    print(f"  Final Total Loss:    {loss_history['total'][-1]:.4f}")
    print(f"  Final Feature Loss:  {loss_history['feat_recon'][-1]:.4f}")
    print(f"  Final Structure Loss: {loss_history['struct_recon'][-1]:.4f}")
    
    # Test on first graph
    print(f"\n{'='*70}")
    print("Testing trained encoder on a sample graph:")
    print(f"{'='*70}")
    
    X_test, edge_index_test = dataset[0]
    X_test = X_test.to(device)
    edge_index_test = edge_index_test.to(device)
    
    with torch.no_grad():
        H_test, X_recon_test = policy.autoencoder(X_test, edge_index_test)
    
    print(f"Input features shape:      {X_test.shape}")
    print(f"Encoded embeddings shape:  {H_test.shape}")
    print(f"Reconstructed shape:       {X_recon_test.shape}")
    print(f"Sample embedding (first node): {H_test[0]}")
    print(f"Feature reconstruction error (MSE): {torch.mean((X_test - X_recon_test)**2).item():.4f}")
    
    # Generate embeddings for all graphs
    print(f"\n{'='*70}")
    print("Generating embeddings for all graphs in dataset:")
    print(f"{'='*70}")
    
    policy.eval_mode()
    all_embeddings = []
    with torch.no_grad():
        for graph_idx, (X, edge_index) in enumerate(dataset):
            embeddings = policy.generate_embeddings(X, edge_index)
            all_embeddings.append(embeddings)
            if (graph_idx + 1) % 5 == 0:
                print(f"  Processed {graph_idx + 1}/{len(dataset)} graphs")
    
    # Save embeddings
    embeddings_path = output_dir / 'Model' / 'gat_embeddings.pt'
    torch.save(all_embeddings, str(embeddings_path))
    print(f"\n✓ Embeddings saved to: {embeddings_path}")
    print(f"Total graphs processed: {len(all_embeddings)}")


def generate_task_embeddings(app: Application,
                             encoder: GATEncoder,
                             device: torch.device = torch.device('cpu'),
                             feature_dim: int = 2) -> Dict[str, torch.Tensor]:
    """
    Generate embeddings for all tasks in an application using a pre-trained encoder.

    Args:
        app: Application object
        encoder: Pre-trained GATEncoder
        device: Device to use for inference
        feature_dim: Feature dimension

    Returns:
        Dictionary mapping task IDs to their embedding tensors
    """
    # Create temporary dataset to reuse _extract_from_application method
    temp_dataset = RealDAGDataset(feature_dim=feature_dim, use_synthetic_fallback=False)
    X, edge_index = temp_dataset._extract_from_application(app)

    if X is None or edge_index is None:
        return {}

    # Get task IDs (excluding Start/Exit)
    tasks = {
        node_id: task
        for node_id, task in app.tasks.items()
        if not (isinstance(node_id, str) and node_id.lower() in {"start", "exit"})
    }
    task_ids = sorted(tasks.keys(), key=lambda x: (isinstance(x, str), x))

    # Generate embeddings
    X = X.to(device)
    edge_index = edge_index.to(device)

    with torch.no_grad():
        embeddings = encoder(X, edge_index)

    # Map embeddings to task IDs
    task_embeddings = {
        task_id: embeddings[idx].cpu()
        for idx, task_id in enumerate(task_ids)
    }

    return task_embeddings


def print_task_importance(app: Application,
                          task_embeddings: Dict[str, torch.Tensor],
                          importance_scores: Dict[str, float]):
    """
    Print task importance analysis in a formatted table.

    Args:
        app: Application object
        task_embeddings: Dictionary mapping task IDs to embeddings
        importance_scores: Dictionary mapping task IDs to importance scores
    """
    if not importance_scores:
        print("No importance scores to display.")
        return

    print(f"\n{'=' * 100}")
    print("TASK IMPORTANCE ANALYSIS")
    print(f"{'=' * 100}\n")

    # Sort by importance score (descending)
    sorted_tasks = sorted(importance_scores.items(), key=lambda x: x[1], reverse=True)

    # Print header
    print(f"{'Rank':<6} {'Task ID':<15} {'Importance':<12} {'Norm':<10} {'Var':<10} {'In-Deg':<8} {'Out-Deg':<8}")
    print(f"{'-' * 6} {'-' * 15} {'-' * 12} {'-' * 10} {'-' * 10} {'-' * 8} {'-' * 8}")

    # Print task information
    for rank, (task_id, importance) in enumerate(sorted_tasks, 1):
        embedding = task_embeddings[task_id]
        norm = torch.norm(embedding, p=2).item()
        variance = embedding.var().item()
        in_degree = app.graph.in_degree(task_id) if task_id in app.graph else 0
        out_degree = app.graph.out_degree(task_id) if task_id in app.graph else 0

        # Create importance bar
        bar_length = int(importance * 30)
        bar = '█' * bar_length + '░' * (30 - bar_length)

        print(
            f"{rank:<6} {str(task_id):<15} {importance:>6.4f} {bar:<5}  {norm:>9.4f}  {variance:>9.4f}  {in_degree:>7}  {out_degree:>7}")

def compute_task_importance(app: Application,
                           task_embeddings: Dict[str, torch.Tensor],
                           method: str = 'combined') -> Dict[str, float]:
    """
    Compute task importance scores based on embeddings and graph structure.

    Args:
        app: Application object
        task_embeddings: Dictionary mapping task IDs to embeddings
        method: Importance computation method:
                - 'embedding_norm': L2 norm of embedding
                - 'embedding_variance': Variance across embedding dimensions
                - 'centrality': Node centrality in the graph
                - 'combined': Weighted combination of multiple metrics

    Returns:
        Dictionary mapping task IDs to importance scores (normalized to [0, 1])
    """
    if not task_embeddings:
        return {}

    scores = {}

    if method in ['embedding_norm', 'combined']:
        # Metric 1: Embedding norm (larger norm = more important)
        embedding_norms = {}
        for task_id, embedding in task_embeddings.items():
            norm = torch.norm(embedding, p=2).item()
            embedding_norms[task_id] = norm

        max_norm = max(embedding_norms.values()) if embedding_norms else 1
        norm_scores = {tid: norm / max_norm for tid, norm in embedding_norms.items()}

    if method in ['embedding_variance', 'combined']:
        # Metric 2: Embedding variance (higher variance = more unique/important)
        embedding_variance = {}
        for task_id, embedding in task_embeddings.items():
            var = embedding.var().item()
            embedding_variance[task_id] = var

        max_var = max(embedding_variance.values()) if embedding_variance else 1
        var_scores = {tid: var / max_var for tid, var in embedding_variance.items()}

    if method in ['centrality', 'combined']:
        # Metric 3: Graph centrality (in-degree + out-degree)
        centrality_scores = {}
        for task_id in task_embeddings.keys():
            in_degree = app.graph.in_degree(task_id) if task_id in app.graph else 0
            out_degree = app.graph.out_degree(task_id) if task_id in app.graph else 0
            centrality = in_degree + out_degree
            centrality_scores[task_id] = centrality

        max_centrality = max(centrality_scores.values()) if centrality_scores else 1
        centrality_scores = {tid: cent / max(max_centrality, 1) for tid, cent in centrality_scores.items()}

    # Compute final scores based on method
    if method == 'embedding_norm':
        scores = norm_scores
    elif method == 'embedding_variance':
        scores = var_scores
    elif method == 'centrality':
        scores = centrality_scores
    elif method == 'combined':
        # Weighted combination: 40% norm + 30% variance + 30% centrality
        for task_id in task_embeddings.keys():
            combined_score = (
                0.4 * norm_scores.get(task_id, 0) +
                0.3 * var_scores.get(task_id, 0) +
                0.3 * centrality_scores.get(task_id, 0)
            )
            scores[task_id] = combined_score
    else:
        raise ValueError(f"Unknown importance method: {method}")

    return scores


def demo_load_and_use_encoder():
    """
    Demonstration of loading and using a pre-trained encoder to generate embeddings
    for a new application DAG.
    """
    print(f"\n{'=' * 70}")
    print("DEMO: Loading Pre-trained Encoder and Generating Embeddings")
    print(f"{'=' * 70}\n")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Step 1: Load pre-trained encoder
    print("Step 1: Loading pre-trained encoder...")
    try:
        encoder = load_pretrained_encoder(
            in_features=2,
            hidden_dim=8,
            num_heads=4,
            device=device
        )
        print(f"  Encoder architecture:\n{encoder}\n")
    except FileNotFoundError as e:
        print(f"  ⚠️  {e}")
        print("  Skipping encoder loading demo (encoder not found).\n")
        return

    # Step 2: Load a sample application
    print("Step 2: Loading a sample application DAG...")
    dag_dir = Path(__file__).parent.parent / "examples" / "artifacts" / "batch_n_4_7" / "dag_data" / "json_format"
    dag_files = sorted(dag_dir.glob("*.json"))
    if not dag_files:
        raise FileNotFoundError(f"No DAG files found in {dag_dir}")

    # Load first DAG
    app = Application.from_json(
        str("C:\\Users\\ASUS\\Downloads\\RayCloudSim-dev-open\\RayCloudSim-dev-open\\examples\\artifacts\\batch_n_4_7\\dag_data\\json_format\\d4b3840d_wn14.json"))
    print(f"  ✓ Loaded application: {app.application_id}")
    print(f"  Tasks: {len(app.tasks)}, Dependencies: {len(list(app.graph.edges()))}\n")

    # Step 3: Generate embeddings
    print("Step 3: Generating embeddings for all tasks...")
    task_embeddings = generate_task_embeddings(app, encoder, device=device, feature_dim=2)
    print(f"  ✓ Generated embeddings for {len(task_embeddings)} tasks\n")

    # Step 4: Compute task importance
    print("Step 4: Computing task importance scores...")
    importance_scores = compute_task_importance(app, task_embeddings, method='combined')
    print(f"  ✓ Computed importance for {len(importance_scores)} tasks\n")

    # Step 5: Display task importance analysis
    print("Step 5: Task importance analysis...")
    print_task_importance(app, task_embeddings, importance_scores)

    # Step 6
    sorted_items = sorted(task_embeddings.items(), key=lambda x: str(x[0]))

    for task_id, embedding in sorted_items:
        print(f"\nTask ID: {task_id}")
        print(f"Embedding dimension: {embedding.shape[0]}")
        print(f"Embedding vector (first 10 values): {embedding[:min(10, len(embedding))]}")
        print(f"Full embedding: {embedding}")

    return task_embeddings, importance_scores

if __name__ == '__main__':
    main()
    # demo_load_and_use_encoder()
