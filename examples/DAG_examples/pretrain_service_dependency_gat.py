"""Unsupervised pretraining for ServiceDependencyGATEncoder.

Implements the GAT pretraining algorithm you provided:
- GAT Encoder Q (L layers)
- GAT Decoder Q_hat (L layers)
- Loss = FeatureLoss + StructureLoss
- Save ONLY the encoder Q

Training data
-------------
We build a dataset of *slot-level service dependency graphs* by sampling DAG
templates and aggregating their service dependencies within each synthetic slot.

Graph convention
----------------
- Graph: nx.DiGraph
- Node: service name (str)
- Edge attr: weight = frequency

Output
------
Saves to examples/Model by default:
- service_dependency_gat_encoder.pt (torch checkpoint)

Note
----
This script requires a working torch + torch_geometric installation.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.task import Application  # noqa: E402
from examples.DAG_examples.service_dependency_encoding import (  # noqa: E402
    ServiceDependencyGATEncoder,
    ServiceVocab,
    _lazy_import_torch,
    _lazy_import_torch_geometric,
    build_default_vocab_from_graphs,
)


def _is_special_task_id(task_id: str) -> bool:
    tail = str(task_id).strip().split(":")[-1]
    return tail.lower() in {"start", "exit"}


def _build_service_dependency_graph_from_application(app: Application) -> nx.DiGraph:
    """Task-edge DAG -> service-edge DAG with frequency weights."""
    counts: Dict[Tuple[str, str], int] = {}
    for u, v in list(app.graph.edges()):
        if _is_special_task_id(str(u)) or _is_special_task_id(str(v)):
            continue
        tu = app.tasks.get(u)
        tv = app.tasks.get(v)
        if tu is None or tv is None:
            continue
        su = tu.get_service_category() if hasattr(tu, "get_service_category") else getattr(tu, "service_category", "")
        sv = tv.get_service_category() if hasattr(tv, "get_service_category") else getattr(tv, "service_category", "")
        su = str(su)
        sv = str(sv)
        if su.strip().lower() in {"start", "exit"} or sv.strip().lower() in {"start", "exit"}:
            continue
        if su == sv:
            continue
        counts[(su, sv)] = counts.get((su, sv), 0) + 1

    g = nx.DiGraph()
    for (su, sv), c in counts.items():
        g.add_edge(su, sv, weight=int(c))
    return g


def load_template_service_graphs(template_dir: Path, *, limit: Optional[int] = None) -> List[nx.DiGraph]:
    if not template_dir.exists() or not template_dir.is_dir():
        raise FileNotFoundError(f"Template dir not found: {template_dir}")

    files = sorted(template_dir.glob("*.json"))
    if limit is not None:
        files = files[: int(limit)]
    if not files:
        raise FileNotFoundError(f"No json templates under: {template_dir}")

    graphs: List[nx.DiGraph] = []
    for fp in files:
        try:
            app = Application.from_json(str(fp), auto_initialize=False)
        except Exception:
            # skip incompatible files
            continue
        g = _build_service_dependency_graph_from_application(app)
        graphs.append(g)

    if not graphs:
        raise RuntimeError("No usable templates loaded (all failed to parse?).")
    return graphs


def merge_graphs(graphs: Sequence[nx.DiGraph]) -> nx.DiGraph:
    """Merge multiple service dependency graphs by summing edge weights."""
    merged = nx.DiGraph()
    for g in graphs:
        for n in g.nodes():
            merged.add_node(str(n))
        for u, v, data in g.edges(data=True):
            w = data.get("weight", 1)
            try:
                wf = float(w)
            except Exception:
                wf = 1.0
            if merged.has_edge(u, v):
                merged[u][v]["weight"] = float(merged[u][v].get("weight", 0.0)) + wf
            else:
                merged.add_edge(u, v, weight=wf)
    return merged


class _ServiceDependencyGATDecoder:
    """A GAT decoder that reconstructs node features from encoded node embeddings."""

    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        heads: int,
        out_dim: int,
        dropout: float,
        device: Optional[str],
    ) -> None:
        torch = _lazy_import_torch()
        GATConv = _lazy_import_torch_geometric()

        self.gat1 = GATConv(in_dim, hidden_dim, heads=heads, dropout=dropout, concat=True)
        self.gat2 = GATConv(hidden_dim * heads, out_dim, heads=1, dropout=dropout, concat=False)
        self.dropout = torch.nn.Dropout(dropout)
        self.activation = torch.nn.ELU()
        self.device = device
        self.to(device)

    def to(self, device: Optional[str]):
        if device is None:
            return self
        for module in [self.gat1, self.gat2, self.dropout, self.activation]:
            module.to(device)
        self.device = device
        return self

    def train(self, mode: bool = True):
        for module in [self.gat1, self.gat2, self.dropout, self.activation]:
            module.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def parameters(self):
        for module in [self.gat1, self.gat2]:
            yield from module.parameters()

    def __call__(self, z, edge_index):
        x = self.dropout(z)
        x = self.gat1(x, edge_index)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.gat2(x, edge_index)
        return x


def feature_loss(x_in, x_recon):
    torch = _lazy_import_torch()
    # Eq.(14): sum ||h_i - h'_i||_2 ; here use mean for scale stability
    return torch.norm(x_in - x_recon, p=2, dim=1).mean()


def structure_loss(z, edge_index, edge_weight=None):
    """Eq.(15) style: -sum log(sigmoid(z_i^T z_j)) for neighbors.

    We treat directed edges (u->v) as neighbor pairs.
    Optionally weight each edge term by edge_weight (frequency).
    """
    torch = _lazy_import_torch()
    if edge_index.numel() == 0:
        return torch.zeros((), dtype=torch.float32, device=z.device)

    src = edge_index[0]
    dst = edge_index[1]
    logits = (z[src] * z[dst]).sum(dim=-1)
    per_edge = -torch.log(torch.sigmoid(logits).clamp_min(1e-9))

    if edge_weight is not None and edge_weight.numel() == per_edge.numel():
        w = edge_weight.clamp_min(0.0)
        denom = w.sum().clamp_min(1e-9)
        return (per_edge * w).sum() / denom

    return per_edge.mean()


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 20
    steps_per_epoch: int = 200
    lr: float = 1e-3

    min_apps_per_slot: int = 1
    max_apps_per_slot: int = 10

    service_emb_dim: int = 32
    gat_hidden_dim: int = 64
    gat_heads: int = 4
    out_dim: int = 64
    dropout: float = 0.1

    device: Optional[str] = None


def pretrain(
    *,
    template_graphs: Sequence[nx.DiGraph],
    vocab: ServiceVocab,
    cfg: TrainConfig,
) -> ServiceDependencyGATEncoder:
    torch = _lazy_import_torch()

    rng = random.Random(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))

    encoder = ServiceDependencyGATEncoder(
        vocab=vocab,
        service_emb_dim=int(cfg.service_emb_dim),
        gat_hidden_dim=int(cfg.gat_hidden_dim),
        gat_heads=int(cfg.gat_heads),
        out_dim=int(cfg.out_dim),
        dropout=float(cfg.dropout),
        device=cfg.device,
    )

    decoder = _ServiceDependencyGATDecoder(
        in_dim=int(cfg.out_dim),
        hidden_dim=int(cfg.gat_hidden_dim),
        heads=int(cfg.gat_heads),
        out_dim=int(cfg.service_emb_dim),
        dropout=float(cfg.dropout),
        device=cfg.device,
    )

    optim = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=float(cfg.lr))

    for epoch in range(int(cfg.epochs)):
        encoder.train(True)
        decoder.train(True)

        total = 0.0
        for _step in range(int(cfg.steps_per_epoch)):
            k = rng.randint(int(cfg.min_apps_per_slot), int(cfg.max_apps_per_slot))
            picked = [template_graphs[rng.randrange(0, len(template_graphs))] for _ in range(k)]
            g = merge_graphs(picked)

            # Forward
            x_in, z, edge_index, edge_weight = encoder.encode_nodes_for_pretrain(g)

            x_recon = decoder(z, edge_index)

            lf = feature_loss(x_in, x_recon)
            ls = structure_loss(z, edge_index, edge_weight=edge_weight)
            loss = lf + ls

            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()

            total += float(loss.item())

        avg = total / max(1, int(cfg.steps_per_epoch))
        print(f"epoch={epoch+1}/{cfg.epochs} loss={avg:.6f}")

    encoder.eval()
    return encoder


def save_encoder(
    *,
    encoder: ServiceDependencyGATEncoder,
    vocab: ServiceVocab,
    cfg: TrainConfig,
    out_path: Path,
) -> None:
    torch = _lazy_import_torch()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "format": "service-dependency-gat-encoder",
        "vocab": list(vocab.services),
        "config": {
            "service_emb_dim": int(cfg.service_emb_dim),
            "gat_hidden_dim": int(cfg.gat_hidden_dim),
            "gat_heads": int(cfg.gat_heads),
            "out_dim": int(cfg.out_dim),
            "dropout": float(cfg.dropout),
        },
        "state_dict": encoder.state_dict(),
    }
    torch.save(ckpt, str(out_path))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pretrain ServiceDependencyGATEncoder (unsupervised)")
    p.add_argument(
        "--dag-template-dir",
        type=str,
        default=str(
            PROJECT_ROOT
            / "examples"
            / "artifacts"
            / "batch_n_100_200_KB"
            / "dag_data"
            / "json_format"
        ),
    )
    p.add_argument("--template-limit", type=int, default=200)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)

    p.add_argument("--min-apps-per-slot", type=int, default=1)
    p.add_argument("--max-apps-per-slot", type=int, default=10)

    p.add_argument("--service-emb-dim", type=int, default=32)
    p.add_argument("--gat-hidden-dim", type=int, default=64)
    p.add_argument("--gat-heads", type=int, default=4)
    p.add_argument("--out-dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)

    p.add_argument("--device", type=str, default=None)

    p.add_argument(
        "--out",
        type=str,
        default=str(PROJECT_ROOT / "examples" / "Model" / "service_dependency_gat_encoder.pt"),
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()

    template_dir = Path(args.dag_template_dir)
    graphs = load_template_service_graphs(template_dir, limit=int(args.template_limit))
    vocab = build_default_vocab_from_graphs(graphs)

    cfg = TrainConfig(
        seed=int(args.seed),
        epochs=int(args.epochs),
        steps_per_epoch=int(args.steps_per_epoch),
        lr=float(args.lr),
        min_apps_per_slot=int(args.min_apps_per_slot),
        max_apps_per_slot=int(args.max_apps_per_slot),
        service_emb_dim=int(args.service_emb_dim),
        gat_hidden_dim=int(args.gat_hidden_dim),
        gat_heads=int(args.gat_heads),
        out_dim=int(args.out_dim),
        dropout=float(args.dropout),
        device=args.device,
    )

    encoder = pretrain(template_graphs=graphs, vocab=vocab, cfg=cfg)
    out_path = Path(args.out)
    save_encoder(encoder=encoder, vocab=vocab, cfg=cfg, out_path=out_path)
    print(f"Saved encoder to: {out_path}")


if __name__ == "__main__":
    main()
