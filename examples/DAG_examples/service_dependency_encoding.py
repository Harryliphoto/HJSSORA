
"""Service dependency graph encoding.

Goal
----
Given W time-slots of *service dependency graphs* (nx.DiGraph), encode each
graph via GAT, then feed the sequence into an LSTM to produce a state encoding.

Input graph convention
----------------------
- Nodes: service names (str)
- Edges: dependency (u -> v)
- Edge attribute: weight (int/float), meaning frequency within the slot

Notes
-----
- This module uses lazy imports for torch / torch_geometric to avoid breaking
  environments where torch isn't available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx

if TYPE_CHECKING:  # pragma: no cover
	import torch
	from torch import Tensor


@dataclass(frozen=True)
class ServiceVocab:
	"""A simple, fixed service vocabulary."""

	services: Tuple[str, ...]
	unk_token: str = "<UNK>"

	def __post_init__(self) -> None:
		if self.unk_token not in self.services:
			object.__setattr__(self, "services", (self.unk_token, *self.services))

	@property
	def index(self) -> Dict[str, int]:
		return {s: i for i, s in enumerate(self.services)}

	def encode(self, service: str) -> int:
		mapping = self.index
		return int(mapping.get(service, mapping[self.unk_token]))

	def encode_many(self, services: Sequence[str]) -> List[int]:
		mapping = self.index
		unk = mapping[self.unk_token]
		return [int(mapping.get(s, unk)) for s in services]


def _lazy_import_torch():
	try:
		import torch  # type: ignore

		return torch
	except Exception as e:  # pragma: no cover
		raise RuntimeError(
			"torch is required for service dependency encoding. "
			"Install a working torch build for your OS/Python env. "
			f"Original error: {e}"
		)


def _lazy_import_torch_geometric():
	try:
		from torch_geometric.nn import GATConv  # type: ignore

		return GATConv
	except Exception as e:  # pragma: no cover
		raise ImportError(
			"torch_geometric is required for GAT encoding. "
			"Install with: pip install torch-geometric (and matching deps for your torch build). "
			f"Original error: {e}"
		)


def _graph_to_tensors(
	graph: nx.DiGraph,
	*,
	vocab: ServiceVocab,
	device: Optional[str] = None,
) -> Tuple["Tensor", "Tensor", "Tensor", List[str]]:
	"""Convert a service dependency nx.DiGraph into tensors.

	Returns:
		service_idx: (N,) long
		edge_index: (2, E) long
		node_weight: (N,) float, derived from incident edge weights
		nodes: stable node ordering used for tensors
	"""
	torch = _lazy_import_torch()

	nodes = sorted([str(n) for n in graph.nodes()])
	if not nodes:
		# Empty graph -> a single <UNK> node (to keep dimensions valid)
		nodes = [vocab.unk_token]

	node_to_i = {n: i for i, n in enumerate(nodes)}
	service_idx = torch.tensor(vocab.encode_many(nodes), dtype=torch.long, device=device)

	edges_u: List[int] = []
	edges_v: List[int] = []

	# For weighted pooling: incident weight sum per node
	node_weight = torch.zeros(len(nodes), dtype=torch.float32, device=device)

	for u, v, data in graph.edges(data=True):
		us = str(u)
		vs = str(v)
		if us not in node_to_i or vs not in node_to_i:
			continue
		ui = node_to_i[us]
		vi = node_to_i[vs]
		edges_u.append(ui)
		edges_v.append(vi)

		w = data.get("weight", 1)
		try:
			wf = float(w)
		except Exception:
			wf = 1.0
		if wf < 0:
			wf = 0.0
		node_weight[ui] += wf
		node_weight[vi] += wf

	if edges_u:
		edge_index = torch.tensor([edges_u, edges_v], dtype=torch.long, device=device)
	else:
		edge_index = torch.empty((2, 0), dtype=torch.long, device=device)

	# Avoid all-zeros weights -> fallback to uniform
	if float(node_weight.sum().item()) <= 0:
		node_weight = torch.ones(len(nodes), dtype=torch.float32, device=device)

	return service_idx, edge_index, node_weight, nodes


def _graph_to_edge_tensors(
	graph: nx.DiGraph,
	*,
	vocab: ServiceVocab,
	device: Optional[str] = None,
) -> Tuple["Tensor", "Tensor", "Tensor", List[str]]:
	"""Convert graph to tensors including edge weights.

	Returns:
		service_idx: (N,) long
		edget_index: (2, E) long
		edge_weight: (E,) float
		nodes: stable node ordering
	"""
	torch = _lazy_import_torch()

	nodes = sorted([str(n) for n in graph.nodes()])
	if not nodes:
		nodes = [vocab.unk_token]
	node_to_i = {n: i for i, n in enumerate(nodes)}

	service_idx = torch.tensor(vocab.encode_many(nodes), dtype=torch.long, device=device)

	edges_u: List[int] = []
	edges_v: List[int] = []
	edge_w: List[float] = []

	for u, v, data in graph.edges(data=True):
		us = str(u)
		vs = str(v)
		if us not in node_to_i or vs not in node_to_i:
			continue
		edges_u.append(node_to_i[us])
		edges_v.append(node_to_i[vs])
		w = data.get("weight", 1)
		try:
			wf = float(w)
		except Exception:
			wf = 1.0
		if wf < 0:
			wf = 0.0
		edge_w.append(wf)

	if edges_u:
		edge_index = torch.tensor([edges_u, edges_v], dtype=torch.long, device=device)
		edge_weight = torch.tensor(edge_w, dtype=torch.float32, device=device)
	else:
		edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
		edge_weight = torch.empty((0,), dtype=torch.float32, device=device)

	return service_idx, edge_index, edge_weight, nodes


class ServiceDependencyGATEncoder:
	"""Encode one service dependency graph into a fixed-length vector via GAT."""

	def __init__(
		self,
		*,
		vocab: ServiceVocab,
		service_emb_dim: int = 32,
		gat_hidden_dim: int = 64,
		gat_heads: int = 4,
		out_dim: int = 64,
		dropout: float = 0.0,
		device: Optional[str] = None,
	) -> None:
		torch = _lazy_import_torch()
		GATConv = _lazy_import_torch_geometric()

		self.vocab = vocab
		self.device = device

		self.embedding = torch.nn.Embedding(len(vocab.services), service_emb_dim)
		self.gat1 = GATConv(service_emb_dim, gat_hidden_dim, heads=gat_heads, dropout=dropout, concat=True)
		self.gat2 = GATConv(gat_hidden_dim * gat_heads, out_dim, heads=1, dropout=dropout, concat=False)

		self.dropout = torch.nn.Dropout(dropout)
		self.activation = torch.nn.ELU()

		self.to(device)  # type: ignore[attr-defined]

	def to(self, device: Optional[str]):
		torch = _lazy_import_torch()
		if device is None:
			return self
		for module in [self.embedding, self.gat1, self.gat2, self.dropout, self.activation]:
			module.to(device)
		self.device = device
		return self

	def train(self, mode: bool = True):
		"""Set underlying torch modules to train/eval mode."""
		for module in [self.embedding, self.gat1, self.gat2, self.dropout, self.activation]:
			module.train(mode)
		return self

	def eval(self):
		return self.train(False)

	def parameters(self):
		"""Yield trainable parameters (for optimizers)."""
		for module in [self.embedding, self.gat1, self.gat2]:
			yield from module.parameters()

	def state_dict(self) -> Dict[str, Dict[str, "Tensor"]]:
		"""Return a torch-like state dict for saving."""
		return {
			"embedding": self.embedding.state_dict(),
			"gat1": self.gat1.state_dict(),
			"gat2": self.gat2.state_dict(),
		}

	def load_state_dict(self, state: Dict[str, Dict[str, "Tensor"]]):
		"""Load weights saved by state_dict()."""
		self.embedding.load_state_dict(state.get("embedding", {}), strict=True)
		self.gat1.load_state_dict(state.get("gat1", {}), strict=True)
		self.gat2.load_state_dict(state.get("gat2", {}), strict=True)
		return self

	def encode_nodes(self, graph: nx.DiGraph) -> "Tensor":
		"""Return node embeddings of shape (N, out_dim)."""
		service_idx, edge_index, _node_weight, _ = _graph_to_tensors(graph, vocab=self.vocab, device=self.device)
		x = self.embedding(service_idx)
		x = self.dropout(x)
		x = self.gat1(x, edge_index)
		x = self.activation(x)
		x = self.dropout(x)
		z = self.gat2(x, edge_index)
		return z

	def encode_nodes_for_pretrain(self, graph: nx.DiGraph) -> Tuple["Tensor", "Tensor", "Tensor", "Tensor"]:
		"""Return (x_in, z, edge_index, edge_weight) for pretraining losses.

		x_in: input node features used for Feature Loss (here: embedding lookup output)
		z: encoded node embeddings (N, out_dim)
		edge_index: (2, E) long
		edge_weight: (E,) float, aligned with edge_index
		"""
		service_idx, edge_index, edge_weight, _nodes = _graph_to_edge_tensors(graph, vocab=self.vocab, device=self.device)
		x_in = self.embedding(service_idx)
		x = self.dropout(x_in)
		x = self.gat1(x, edge_index)
		x = self.activation(x)
		x = self.dropout(x)
		z = self.gat2(x, edge_index)
		return x_in, z, edge_index, edge_weight

	def encode(self, graph: nx.DiGraph) -> "Tensor":
		"""Return a graph embedding of shape (out_dim,)."""
		torch = _lazy_import_torch()

		service_idx, edge_index, node_weight, _ = _graph_to_tensors(graph, vocab=self.vocab, device=self.device)
		x = self.embedding(service_idx)
		x = self.dropout(x)

		x = self.gat1(x, edge_index)
		x = self.activation(x)
		x = self.dropout(x)

		x = self.gat2(x, edge_index)

		# Weighted mean pooling (weights derived from dependency frequencies)
		w = node_weight.unsqueeze(-1)  # (N,1)
		pooled = (x * w).sum(dim=0) / w.sum(dim=0).clamp_min(1e-9)
		return pooled


class ServiceDependencySequenceEncoder:
	"""Encode a window of W slot graphs using (GAT -> LSTM)."""

	def __init__(
		self,
		*,
		graph_encoder: ServiceDependencyGATEncoder,
		window_size: int,
		lstm_hidden_dim: int = 128,
		lstm_layers: int = 1,
		dropout: float = 0.0,
		device: Optional[str] = None,
	) -> None:
		torch = _lazy_import_torch()
		if window_size <= 0:
			raise ValueError("window_size must be positive")

		self.graph_encoder = graph_encoder
		self.window_size = int(window_size)

		# Infer graph embedding dim from graph_encoder.gat2 out features by a dry run on empty graph
		dummy = nx.DiGraph()
		graph_emb_dim = int(self.graph_encoder.encode(dummy).shape[-1])

		self.lstm = torch.nn.LSTM(
			input_size=graph_emb_dim,
			hidden_size=int(lstm_hidden_dim),
			num_layers=int(lstm_layers),
			batch_first=True,
			dropout=float(dropout) if int(lstm_layers) > 1 else 0.0,
		)
		self.device = device
		self.to(device)

	def to(self, device: Optional[str]):
		if device is None:
			return self
		self.graph_encoder.to(device)
		self.lstm.to(device)
		self.device = device
		return self

	def encode_window(self, slot_graphs: Sequence[nx.DiGraph]) -> "Tensor":
		"""Encode exactly W graphs into a single state vector.

		Returns:
			state: (lstm_hidden_dim,)
		"""
		torch = _lazy_import_torch()
		if len(slot_graphs) != self.window_size:
			raise ValueError(f"Expected {self.window_size} graphs, got {len(slot_graphs)}")

		graph_embs = [self.graph_encoder.encode(g) for g in slot_graphs]
		seq = torch.stack(graph_embs, dim=0).unsqueeze(0)  # (1, W, D)
		out, (h_n, _c_n) = self.lstm(seq)
		# Use last layer's hidden state at final time step
		state = h_n[-1, 0, :]  # (H,)
		return state

	def encode_from_slot_dict(
		self,
		slot_graphs: Dict[int, nx.DiGraph],
		*,
		end_slot_inclusive: int,
	) -> "Tensor":
		"""Convenience: build a window [end-W+1, end] from a dict and encode it.

		Missing slots are treated as empty graphs.
		"""
		start = int(end_slot_inclusive) - self.window_size + 1
		window: List[nx.DiGraph] = []
		for s in range(start, int(end_slot_inclusive) + 1):
			window.append(slot_graphs.get(int(s), nx.DiGraph()))
		return self.encode_window(window)


def build_default_vocab_from_graphs(graphs: Iterable[nx.DiGraph]) -> ServiceVocab:
	"""Build a fixed vocab from observed graphs (union of all node names)."""
	services: List[str] = []
	seen = set()
	for g in graphs:
		for n in g.nodes():
			s = str(n)
			if s not in seen:
				seen.add(s)
				services.append(s)
	return ServiceVocab(tuple(sorted(services)))


def load_pretrained_service_dependency_gat_encoder(
	checkpoint_path: str,
	*,
	device: Optional[str] = None,
) -> ServiceDependencyGATEncoder:
	"""Load a pretrained ServiceDependencyGATEncoder checkpoint.

	The expected checkpoint format matches the output of
	`examples/DAG_examples/pretrain_service_dependency_gat.py`.
	"""
	torch = _lazy_import_torch()
	ckpt = torch.load(checkpoint_path, map_location=device)
	services = tuple(str(s) for s in ckpt.get("vocab", ()))
	vocab = ServiceVocab(services)
	cfg = ckpt.get("config", {})

	encoder = ServiceDependencyGATEncoder(
		vocab=vocab,
		service_emb_dim=int(cfg.get("service_emb_dim", 32)),
		gat_hidden_dim=int(cfg.get("gat_hidden_dim", 64)),
		gat_heads=int(cfg.get("gat_heads", 4)),
		out_dim=int(cfg.get("out_dim", 64)),
		dropout=float(cfg.get("dropout", 0.0)),
		device=device,
	)
	state = ckpt.get("state_dict", {})
	encoder.load_state_dict(state)
	encoder.eval()
	return encoder

