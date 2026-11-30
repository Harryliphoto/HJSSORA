"""
Demonstration script for GAT Auto-Encoder inference and task importance computation.

This script demonstrates how to:
1. Load a pre-trained GAT encoder
2. Generate task embeddings for a new application
3. Compute task importance scores
4. Visualize the results

The training logic has been moved to train_gat_autoencoder.py
The model definitions are in policies/gat_policy.py
"""

import torch
from pathlib import Path
from typing import Dict
import sys

from core.task import Application
from examples.PPO_offloading.train_gat_autoencoder import RealDAGDataset
from policies.gat_policy import GATEncoder, load_pretrained_encoder

sys.path.insert(0, str(Path(__file__).parent.parent))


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

    print(f"\n{'='*100}")
    print("TASK IMPORTANCE ANALYSIS")
    print(f"{'='*100}\n")

    # Sort by importance score (descending)
    sorted_tasks = sorted(importance_scores.items(), key=lambda x: x[1], reverse=True)

    # Print header
    print(f"{'Rank':<6} {'Task ID':<15} {'Importance':<12} {'Norm':<10} {'Var':<10} {'In-Deg':<8} {'Out-Deg':<8}")
    print(f"{'-'*6} {'-'*15} {'-'*12} {'-'*10} {'-'*10} {'-'*8} {'-'*8}")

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

        print(f"{rank:<6} {str(task_id):<15} {importance:>6.4f} {bar:<5}  {norm:>9.4f}  {variance:>9.4f}  {in_degree:>7}  {out_degree:>7}")


def demo_load_and_use_encoder():
    """
    Demonstration of loading and using a pre-trained encoder to generate embeddings
    for a new application DAG.
    """
    print(f"\n{'='*70}")
    print("DEMO: Loading Pre-trained Encoder and Generating Embeddings")
    print(f"{'='*70}\n")
    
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
    app = Application.from_json(str("C:\\Users\\ASUS\\Downloads\\RayCloudSim-dev-open\\RayCloudSim-dev-open\\examples\\artifacts\\batch_n_4_7\\dag_data\\json_format\\d4b3840d_wn14.json"))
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
    
    return task_embeddings, importance_scores

if __name__ == '__main__':
    # Demo: Load and use the pre-trained encoder
    print(f"\n{'='*70}")
    print("DEMO: Using the Pre-trained Encoder")
    print(f"{'='*70}")
    demo_load_and_use_encoder()
