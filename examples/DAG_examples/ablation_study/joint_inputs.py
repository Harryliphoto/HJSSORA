"""Immutable raw graph replay and differentiable batched re-encoding."""
from __future__ import annotations
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from examples.DAG_examples.service_dependency_encoding import ServiceVocab,_graph_to_tensors


def signature(*arrays):
    h=hashlib.sha256()
    for value in arrays:
        a=np.ascontiguousarray(value);h.update(str((a.shape,str(a.dtype))).encode());h.update(a.tobytes())
    return h.hexdigest()


def immutable(value,dtype):
    a=np.array(value,dtype=dtype,copy=True);a.setflags(write=False);return a


class TaskRegistry:
    def __init__(self):
        self.records={};self.keys={}

    def add(self,features,edges):
        x=immutable(features,np.float32);e=immutable(edges,np.int64)
        if x.ndim!=2 or x.shape[1]!=2 or not len(x) or e.ndim!=2 or e.shape[0]!=2:
            raise ValueError('invalid raw task graph shapes')
        if not np.isfinite(x).all() or (e.size and (e.min()<0 or e.max()>=len(x))):
            raise ValueError('invalid raw task graph values')
        key=signature(x,e)
        if key not in self.keys:
            gid=len(self.records)+1
            if gid>=2**24: raise ValueError('raw graph ID exceeds exact float32 integer capacity')
            self.keys[key]=gid;self.records[gid]=(x,e)
        return self.keys[key]

    def restore(self,other):
        self.records=other.records;self.keys=other.keys

    def encode(self,markers,gat,mask):
        valid=mask.bool() if mask is not None else markers[:,:,0]>0
        ids=markers[:,:,0].long();nodes=markers[:,:,1].long()
        used=sorted(set(ids[valid].detach().cpu().tolist()))
        if not used:return markers.new_zeros((*markers.shape[:2],32))
        if any(gid not in self.records for gid in used):raise ValueError('task replay references missing raw graph')
        xs=[];edges=[];offsets={};offset=0
        for gid in used:
            x,e=self.records[gid];offsets[gid]=offset;xs.append(x);edges.append(e+offset);offset+=len(x)
        device=markers.device
        x=torch.as_tensor(np.concatenate(xs),device=device)
        e=torch.as_tensor(np.concatenate(edges,axis=1),device=device)
        z=gat(x,e)
        index=torch.zeros_like(ids)
        for gid in used:
            selected=valid & (ids==gid)
            if torch.any(nodes[selected]<0) or torch.any(nodes[selected]>=len(self.records[gid][0])):
                raise ValueError('raw task node index outside graph')
            index=torch.where(selected,nodes+offsets[gid],index)
        out=z[index.reshape(-1)].reshape(*ids.shape,z.shape[-1])
        return out.masked_fill(~valid[:,:,None],0)


class ServiceRegistry:
    def __init__(self,services):
        self.vocab=ServiceVocab(tuple(services));self.graphs={};self.graph_keys={}
        self.windows={};self.window_keys={}

    def add_window(self,graphs):
        if len(graphs)!=5:raise ValueError('service replay requires five raw slot graphs')
        gids=[]
        for graph in graphs:
            ids,edges,weights,_=_graph_to_tensors(graph,vocab=self.vocab,device='cpu')
            values=(immutable(ids.numpy(),np.int64),immutable(edges.numpy(),np.int64),immutable(weights.numpy(),np.float32))
            key=signature(*values)
            if key not in self.graph_keys:
                gid=len(self.graphs)+1;self.graph_keys[key]=gid;self.graphs[gid]=values
            gids.append(self.graph_keys[key])
        key=tuple(gids)
        if key not in self.window_keys:
            cid=len(self.windows)+1
            if cid>=2**24:raise ValueError('service context ID exceeds float32 capacity')
            self.window_keys[key]=cid;self.windows[cid]=key
        return self.window_keys[key]

    def encode(self,context_ids,service,sequence):
        device=next(service.parameters()).device
        ids=[int(x) for x in context_ids.detach().cpu().tolist()]
        positions=[i for i,x in enumerate(ids) if x!=0]
        if any(ids[i] not in self.windows for i in positions):raise ValueError('cache replay references missing raw context')
        result=torch.zeros((len(ids),128),device=device)
        if not positions:return result
        windows=[self.windows[ids[i]] for i in positions]
        gids=sorted({gid for window in windows for gid in window})
        service_ids=[];edges=[];weights=[];groups=[];offset=0
        for group,gid in enumerate(gids):
            s,e,w=self.graphs[gid];service_ids.append(s);edges.append(e+offset);weights.append(w)
            groups.append(np.full(len(s),group,dtype=np.int64));offset+=len(s)
        sid=torch.as_tensor(np.concatenate(service_ids),device=device)
        edge=torch.as_tensor(np.concatenate(edges,axis=1),device=device)
        weight=torch.as_tensor(np.concatenate(weights),device=device)
        group=torch.as_tensor(np.concatenate(groups),device=device)
        z=service.gat2(F.elu(service.gat1(service.embedding(sid),edge)),edge)
        pooled=torch.zeros((len(gids),64),device=device).index_add(0,group,z*weight[:,None])
        denominator=torch.zeros(len(gids),device=device).index_add(0,group,weight).clamp_min(1e-9)
        pooled=pooled/denominator[:,None]
        mapping={gid:i for i,gid in enumerate(gids)}
        lookup=torch.tensor([[mapping[x] for x in window] for window in windows],device=device)
        encoded=sequence(pooled[lookup])[1][0][-1]
        return result.index_copy(0,torch.tensor(positions,device=device),encoded)
