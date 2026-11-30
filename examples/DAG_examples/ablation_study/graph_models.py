"""Train-only pretrained graph encoders for the separately authorized baseline."""
from __future__ import annotations

from collections import Counter
import random
from pathlib import Path

import networkx as nx
import torch
from torch import nn
import torch.nn.functional as F

from policies.gat_policy import GATAutoEncoder
from examples.DAG_examples.service_dependency_encoding import ServiceVocab, _graph_to_tensors
from .components import ServiceTypeMLPEncoder, encoding_edges


class ServiceGraphModel(nn.Module):
    def __init__(self, vocab, mlp=False):
        super().__init__()
        self.vocab = vocab
        self.mlp = ServiceTypeMLPEncoder(vocab=vocab) if mlp else None
        if not mlp:
            from torch_geometric.nn import GATConv
            self.embedding = nn.Embedding(len(vocab.services),32)
            self.gat1 = GATConv(32,64,heads=4,concat=True,dropout=0.)
            self.gat2 = GATConv(256,64,heads=1,concat=False,dropout=0.)

    @property
    def device(self):
        return next(self.parameters()).device

    def encode_nodes(self, graph):
        if self.mlp is not None:
            return self.mlp.encode_nodes(graph)
        ids, edges, _, _ = _graph_to_tensors(graph,vocab=self.vocab,device=self.device)
        return self.gat2(F.elu(self.gat1(self.embedding(ids),edges)),edges)

    def encode(self, graph):
        _,_,weights,_ = _graph_to_tensors(graph,vocab=self.vocab,device=self.device)
        z = self.encode_nodes(graph)
        return (z*weights[:,None]).sum(0)/weights.sum().clamp_min(1e-9)


class FrozenGraphBundle(nn.Module):
    def __init__(self, services, variant):
        super().__init__()
        if variant not in ('repaired_full','no_type_gat','forward_gat'):
            raise ValueError(variant)
        self.variant = variant
        self.vocab = ServiceVocab(tuple(services))
        self.task = GATAutoEncoder(2,8,4,dropout=0.)
        self.service = ServiceGraphModel(self.vocab,mlp=variant=='no_type_gat')
        self.lstm = nn.LSTM(64,128,batch_first=True)
        self.node_decoder = nn.Linear(64,len(self.vocab.services))
        self.demand_decoder = nn.Linear(128,len(self.vocab.services))

    @property
    def device(self):
        return next(self.parameters()).device

    def sequence(self, graphs):
        seq = torch.stack([self.service.encode(g) for g in graphs])[None]
        return self.lstm(seq)[1][0][-1,0]

    def freeze(self):
        self.eval()
        self.requires_grad_(False)
        return self


def embed_application(app,bundle,cache=None,key=None):
    app.recompute_features()
    edges = encoding_edges(app,'forward' if bundle.variant=='forward_gat' else 'reverse')
    x = app.task_feature_matrix.to(bundle.device)
    if cache is not None and key in cache:
        cached_x,cached_e,z = cache[key]
        if not torch.equal(x.cpu(),cached_x) or not torch.equal(edges,cached_e):
            raise ValueError('template features/encoding edges changed within a frozen run')
    else:
        with torch.no_grad():
            z = bundle.task.encoder(x,edges.to(bundle.device)).cpu()
        if cache is not None:
            cache[key]=(x.cpu(),edges.clone(),z)
    if not torch.isfinite(z).all() or not torch.any(z!=0):
        raise RuntimeError('invalid/zero task GAT embedding')
    for tid,index in app.task_id_to_index.items():
        app.tasks[tid].set_embedding(z[index].clone())
    return app


def pretrain_step(model,optimizer,x,edges,graphs,demand):
    model.train()
    x,edges,demand=x.to(model.device),edges.to(model.device),demand.to(model.device)
    if model.variant!='forward_gat': edges=edges.flip(0)
    _,reconstruction=model.task(x,edges)
    ids,_,_,_=_graph_to_tensors(graphs[-1],vocab=model.vocab,device=model.device)
    loss=F.mse_loss(reconstruction,x)
    loss=loss+F.cross_entropy(model.node_decoder(model.service.encode_nodes(graphs[-1])),ids)
    loss=loss+F.mse_loss(torch.softmax(model.demand_decoder(model.sequence(graphs)),dim=-1),demand)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    for label,module in [('task',model.task.encoder),('service',model.service),('lstm',model.lstm)]:
        gradients=[p.grad for p in module.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients) or not any(torch.any(g!=0) for g in gradients):
            raise RuntimeError(f'{label} pretraining gradient invalid/absent')
    optimizer.step()
    return float(loss.detach())


def training_corpus(train_dir,seed):
    """Same arrivals/template distribution, drawn exclusively from train DAGs."""
    from examples.DAG_examples import demo10_dag_with_reuse as demo
    templates=sorted(Path(train_dir).glob('*.json'))
    if not templates: raise ValueError('empty training split')
    apps=[demo.load_application_from_template(p,application_id=f'pretrain_{i}',src_name='TD0') for i,p in enumerate(templates)]
    features=[];single=[];counts=[]
    for app in apps:
        features.append(app.recompute_features())
        single.append(demo.build_service_dependency_graph_for_apps([app]))
        counts.append(Counter(str(t.service_category) for k,t in app.tasks.items() if str(k).lower() not in ('start','exit')))
    services=tuple(sorted(set().union(*(set(c) for c in counts))))
    vocab=ServiceVocab(services)
    rng=random.Random(seed+700000)
    slots=[];demands=[]
    for _ in range(200):
        graph=nx.DiGraph(); demand=Counter()
        for td in range(20):
            if rng.random()>=.7: continue
            i=rng.randrange(len(apps));g=single[i]
            graph.add_nodes_from(g.nodes());demand.update(counts[i])
            for u,v,data in g.edges(data=True):
                weight=data.get('weight',1)+graph.get_edge_data(u,v,{}).get('weight',0)
                graph.add_edge(u,v,weight=weight)
        target=torch.tensor([demand.get(s,0) for s in vocab.services],dtype=torch.float32)
        if not target.sum(): target[0]=1
        slots.append(graph);demands.append(target/target.sum())
    return services,features,slots,demands,templates
