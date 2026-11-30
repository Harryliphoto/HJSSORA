"""Process-local graph data-flow repair; shared defaults are never changed."""
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
import numpy as np
import networkx as nx
import torch

from policies.DAG.d3qn_cache_policy import D3QNCachePolicy,DuelingD3QNNet
from .evaluation import digest
from .graph_models import embed_application


class GraphCachePolicy(D3QNCachePolicy):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.graph_context=np.zeros(128,dtype=np.float32)
        self.obs_dim+=128
        self.lstm_input_dim=self.obs_dim
        hidden=self.eval_net.fc1.out_features
        lstm_hidden=self.eval_net.lstm.hidden_size
        self.eval_net=DuelingD3QNNet(obs_dim=self.obs_dim,n_services=self.n_services,
            lstm_input_dim=self.obs_dim,lstm_hidden_dim=lstm_hidden,hidden_dim=hidden).to(self.device)
        self.target_net=DuelingD3QNNet(obs_dim=self.obs_dim,n_services=self.n_services,
            lstm_input_dim=self.obs_dim,lstm_hidden_dim=lstm_hidden,hidden_dim=hidden).to(self.device)
        self.optimizer=torch.optim.Adam(self.eval_net.parameters(),lr=kwargs.get('lr',2e-5))
        self._sync_target()
        if self.centralized and self.num_nodes is not None: self._init_global_nets(self.num_nodes)

    def build_state(self,node):
        return np.concatenate([super().build_state(node),self.graph_context]).astype(np.float32)


class SequenceAdapter:
    def __init__(self,bundle,cache,window=5):
        self.bundle,self.cache,self.window_size=bundle,cache,window
        self.encoded={}

    def encode_from_slot_dict(self,graphs,*,end_slot_inclusive):
        with torch.no_grad():
            seq=[]
            for slot in range(end_slot_inclusive-self.window_size+1,end_slot_inclusive+1):
                if slot not in self.encoded:
                    self.encoded[slot]=self.bundle.service.encode(graphs.get(slot,nx.DiGraph()))
                seq.append(self.encoded[slot])
            state=self.bundle.lstm(torch.stack(seq)[None])[1][0][-1,0]
            if not torch.isfinite(state).all(): raise RuntimeError('nonfinite service sequence encoding')
            self.cache.graph_context=state.cpu().numpy().copy()
            return state


@contextmanager
def repaired_runtime(bundle,evidence):
    from examples.DAG_examples import demo10_dag_with_reuse as demo
    loader,episode=demo.load_application_from_template,demo.run_episode
    cached={}
    frozen_hash=digest(bundle.state_dict())
    def load(path,**kwargs):
        app=embed_application(loader(path,**kwargs),bundle,cached,str(path))
        evidence['embedded_applications']=evidence.get('embedded_applications',0)+1
        return app
    def run(**kwargs):
        cache=kwargs['cache_policy']
        cache.graph_context=np.zeros(128,dtype=np.float32)
        kwargs['service_seq_encoder']=SequenceAdapter(bundle,cache)
        before=digest(bundle.state_dict())
        result=episode(**kwargs)
        if before!=frozen_hash or digest(bundle.state_dict())!=frozen_hash:
            raise RuntimeError('frozen pretrained encoder changed during RL/evaluation')
        evidence['frozen_episode_checks']=evidence.get('frozen_episode_checks',0)+1
        evidence['frozen_hash']=frozen_hash
        states=result[3]
        # The simulator catches diagnostic encoder exceptions; reject them here.
        if states and any(isinstance(v,dict) and 'error' in v for v in states.values()):
            raise RuntimeError('service encoding failed inside simulator')
        if not np.isfinite(cache.graph_context).all() or not np.any(cache.graph_context):
            raise RuntimeError('service encoder never reached cache state')
        evidence['graph_context_nonzero']=True
        return result
    with ExitStack() as stack:
        stack.enter_context(patch.object(demo,'load_application_from_template',load))
        stack.enter_context(patch.object(demo,'run_episode',run))
        stack.enter_context(patch.object(demo,'D3QNCachePolicy',GraphCachePolicy))
        yield
