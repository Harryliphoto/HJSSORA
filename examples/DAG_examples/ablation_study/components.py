"""Alternative encoders; none changes a shared policy's default behavior.

The graph alternatives are unit-testable, but must not be wired into the original
Full's inactive graph paths. Only TokenMLPBackbone is used by eligible training.
"""
from __future__ import annotations

import torch
from torch import nn

from examples.DAG_examples.service_dependency_encoding import _graph_to_tensors


class TokenMLPBackbone(nn.Module):
    """Per-token MLP, masked mean context and per-token context fusion.

    Width is fixed at 2 * model_dim before experiments. Token count, projections,
    type/position embeddings and actor/critic interfaces match the original.
    """
    def __init__(self, *, task_dim, node_dim, model_dim, num_heads, num_layers,
                 dropout, max_tasks, num_nodes):
        super().__init__()
        self.max_tasks, self.num_nodes, self.model_dim = int(max_tasks), int(num_nodes), int(model_dim)
        self.task_proj = nn.Linear(task_dim, model_dim)
        self.node_proj = nn.Linear(node_dim, model_dim)
        self.token_type = nn.Embedding(2, model_dim)
        self.pos_embed = nn.Embedding(max_tasks + num_nodes, model_dim)
        blocks = []
        for _ in range(num_layers):
            blocks.extend([nn.Linear(model_dim, 2 * model_dim), nn.GELU(),
                           nn.Dropout(dropout), nn.Linear(2 * model_dim, model_dim)])
        self.token_mlp = nn.Sequential(*blocks)
        self.fusion = nn.Sequential(nn.Linear(2 * model_dim, 2 * model_dim), nn.GELU(),
                                    nn.Linear(2 * model_dim, model_dim), nn.LayerNorm(model_dim))

    def forward(self, *, task_embs, node_feats, task_mask=None):
        batch, nt, _ = task_embs.shape
        nnodes = node_feats.shape[1]
        seq = torch.cat([self.task_proj(task_embs), self.node_proj(node_feats)], dim=1)
        types = torch.zeros((batch, nt + nnodes), device=seq.device, dtype=torch.long)
        types[:, nt:] = 1
        positions = torch.arange(nt + nnodes, device=seq.device)[None, :]
        seq = seq + self.token_type(types) + self.pos_embed(positions)
        padding = torch.zeros((batch, nt + nnodes), device=seq.device, dtype=torch.bool)
        if task_mask is not None:
            padding[:, :nt] = ~task_mask.bool()
        # Zero before the MLP as well, so arbitrary/NaN padding cannot leak.
        seq = seq.masked_fill(padding.unsqueeze(-1), 0)
        tokens = self.token_mlp(seq).masked_fill(padding.unsqueeze(-1), 0)
        count = (~padding).sum(dim=1, keepdim=True).clamp_min(1).unsqueeze(-1)
        context = tokens.sum(dim=1, keepdim=True) / count
        output = self.fusion(torch.cat([tokens, context.expand_as(tokens)], dim=-1))
        return output.masked_fill(padding.unsqueeze(-1), 0), padding


def encoding_edges(app, direction):
    """Return independent encoding tensors without changing the scheduling DAG."""
    if direction not in {'forward', 'reverse'}:
        raise ValueError('direction must be forward or reverse')
    if app.edge_index is None:
        raise RuntimeError('recompute_features must precede encoding_edges')
    edges = app.edge_index.clone()
    return edges if direction == 'forward' else edges.flip(0).contiguous()


class ServiceTypeMLPEncoder(nn.Module):
    """Type lookup + shared MLP, retaining Full's incident-weight readout.

    Message passing is removed. Graph-level outputs may still depend on edges
    through the original readout weights; this is deliberately not called an
    elimination of all dependency information.
    """
    def __init__(self, *, vocab, service_emb_dim=32, gat_hidden_dim=64,
                 gat_heads=4, out_dim=64, dropout=0.0, device=None):
        super().__init__()
        self.vocab = vocab
        self.embedding = nn.Embedding(len(vocab.services), service_emb_dim)
        self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(service_emb_dim, gat_hidden_dim * gat_heads),
                                 nn.ELU(), nn.Dropout(dropout), nn.Linear(gat_hidden_dim * gat_heads, out_dim))
        if device is not None:
            self.to(device)

    @property
    def device(self):
        return self.embedding.weight.device

    def encode_nodes(self, graph):
        # Same sorted service/UNK convention as Full; adjacency is unused here.
        nodes = sorted(str(n) for n in graph.nodes()) or [self.vocab.unk_token]
        ids = torch.tensor(self.vocab.encode_many(nodes), dtype=torch.long, device=self.device)
        return self.mlp(self.embedding(ids))

    def encode(self, graph):
        _, _, weights, _ = _graph_to_tensors(graph, vocab=self.vocab, device=self.device)
        nodes = self.encode_nodes(graph)
        return (nodes * weights[:, None]).sum(0) / weights.sum().clamp_min(1e-9)
