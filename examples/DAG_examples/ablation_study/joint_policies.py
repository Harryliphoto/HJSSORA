"""Task GAT+Transformer PPO and service GAT+LSTM D3QN reward training."""
from __future__ import annotations
import numpy as np
import random
import torch
from torch import nn
from policies.gat_policy import GATEncoder
from policies.DAG.tianshou_ppo_policy import _TransformerBackbone,TianshouPPOOffloadingPolicy
from .graph_models import ServiceGraphModel
from .graph_runtime import GraphCachePolicy
from .evaluation import digest

ACTIVE_TASK_REGISTRY=None
ACTIVE_SERVICE_REGISTRY=None
SMOKE_CACHE_BATCH=None


def capture(modules):return {name:digest(m.state_dict()) for name,m in modules.items()}


def update_audit(modules,before,audit):
    audit['optimizer_updates']=audit.get('optimizer_updates',0)+1
    for name,module in modules.items():
        gradients=[p.grad for p in module.parameters() if p.grad is not None]
        if any(not torch.isfinite(g).all() for g in gradients):raise RuntimeError(f'nonfinite reward gradient: {name}')
        changed=before[name]!=digest(module.state_dict())
        positive=any(bool(torch.any(g!=0)) for g in gradients)
        entry=audit.setdefault(name,dict(updates_with_nonzero_gradient=0,updates_with_weight_change=0))
        entry['updates_with_nonzero_gradient']+=int(positive)
        entry['updates_with_weight_change']+=int(changed)


class JointTaskBackbone(_TransformerBackbone):
    def __init__(self,*,registry=None,**kwargs):
        super().__init__(**kwargs)
        self.registry=registry if registry is not None else ACTIVE_TASK_REGISTRY
        if self.registry is None:raise RuntimeError('joint task registry must be active')
        self.task_gat=GATEncoder(2,8,4,dropout=0.)

    def forward(self,*,task_embs,node_feats,task_mask=None):
        embeddings=self.registry.encode(task_embs,self.task_gat,task_mask)
        return super().forward(task_embs=embeddings,node_feats=node_feats,task_mask=task_mask)


class JointPPOPolicy(TianshouPPOOffloadingPolicy):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.joint_audit={}

    def _task_embedding(self,task):
        if not hasattr(task,'_joint_graph_id'):raise RuntimeError('task lacks raw graph replay metadata')
        marker=np.zeros(self.task_embedding_dim,dtype=np.float32)
        marker[:2]=[task._joint_graph_id,task._joint_node_index]
        return marker

    def joint_modules(self):
        return dict(actor_task_gat=self.backbone_actor.task_gat,critic_task_gat=self.backbone_critic.task_gat,
                    actor_transformer=self.backbone_actor.encoder,critic_transformer=self.backbone_critic.encoder)

    def update(self):
        modules=self.joint_modules();before=capture(modules)
        old_steps=max((float(s['step']) for s in self.policy.optim.state.values() if 'step' in s),default=0)
        result=super().update()
        new_steps=max((float(s['step']) for s in self.policy.optim.state.values() if 'step' in s),default=0)
        if new_steps>old_steps:update_audit(modules,before,self.joint_audit)
        return result


class JointCacheNetwork(nn.Module):
    def __init__(self,q_net,registry,*,num_nodes,base_dim):
        super().__init__()
        self.q_net=q_net;self.registry=registry;self.num_nodes=num_nodes;self.base_dim=base_dim
        self.service=ServiceGraphModel(registry.vocab)
        self.sequence=nn.LSTM(64,128,batch_first=True)

    def forward(self,state,history):
        b=state.shape[0];n=self.num_nodes;dim=self.base_dim+128
        nodes=state.reshape(b,n,dim);past=history.reshape(b,history.shape[1],n,dim)
        ids=torch.cat([nodes[:,0,self.base_dim],past[:,:,0,self.base_dim].reshape(-1)]).long()
        unique,inverse=torch.unique(ids,return_inverse=True)
        contexts=self.registry.encode(unique,self.service,self.sequence)[inverse]
        current=contexts[:b,None,:].expand(-1,n,-1)
        old=contexts[b:].reshape(b,history.shape[1],1,128).expand(-1,-1,n,-1)
        obs=torch.cat([nodes[:,:,:self.base_dim],current],dim=-1).reshape(b,-1)
        seq=torch.cat([past[:,:,:,:self.base_dim],old],dim=-1).reshape(b,history.shape[1],-1)
        return self.q_net(obs,seq)


class JointCachePolicy(GraphCachePolicy):
    def __init__(self,*,service_registry=None,task_registry=None,**kwargs):
        if SMOKE_CACHE_BATCH is not None:kwargs['batch_size']=SMOKE_CACHE_BATCH
        super().__init__(**kwargs)
        if not self.centralized or self.num_nodes is None:raise ValueError('joint cache requires centralized nodes')
        self.service_registry=service_registry if service_registry is not None else ACTIVE_SERVICE_REGISTRY
        self.task_registry=task_registry if task_registry is not None else ACTIVE_TASK_REGISTRY
        if self.service_registry is None:raise RuntimeError('joint service registry must be active')
        base_dim=self.obs_dim-128
        self.global_eval_net=JointCacheNetwork(self.global_eval_net,self.service_registry,num_nodes=self.num_nodes,base_dim=base_dim).to(self.device)
        self.global_target_net=JointCacheNetwork(self.global_target_net,self.service_registry,num_nodes=self.num_nodes,base_dim=base_dim).to(self.device)
        self._sync_global_target()
        self.global_target_net.requires_grad_(False)
        self.global_optimizer=torch.optim.Adam(self.global_eval_net.parameters(),lr=kwargs.get('lr',2e-5))
        self.joint_audit=dict(ppo={},cache={})

    def set_graph_context(self,context_id):
        if context_id not in self.service_registry.windows:raise ValueError('unknown raw service context')
        self.graph_context=np.zeros(128,dtype=np.float32);self.graph_context[0]=context_id

    def learn_global(self):
        if len(self._global_replay)<self.batch_size:return None
        modules=dict(service_gat=self.global_eval_net.service,service_lstm=self.global_eval_net.sequence,cache_q=self.global_eval_net.q_net)
        before=capture(modules)
        batch=random.sample(self._global_replay,self.batch_size)
        def stack(name,dtype=torch.float32):
            return torch.as_tensor(np.stack([getattr(b,name) for b in batch]),dtype=dtype,device=self.device)
        state,history=stack('state'),stack('lstm_state')
        actions,reward=stack('action',torch.long),stack('reward')
        next_state,next_history=stack('next_state'),stack('next_lstm_state')
        done=stack('done')
        predicted=self.global_eval_net(state,history)
        with torch.no_grad():
            next_actions=self.global_eval_net(next_state,next_history).argmax(dim=-1,keepdim=True)
            next_q=self.global_target_net(next_state,next_history).gather(-1,next_actions).squeeze(-1)
            target=reward+(1-done[:,None,None])*self.gamma*next_q
        chosen=predicted.gather(-1,actions.unsqueeze(-1)).squeeze(-1)
        loss=self.criterion(chosen,target).mean()
        self.global_optimizer.zero_grad(set_to_none=True)
        loss.backward();self.global_optimizer.step()
        update_audit(modules,before,self.joint_audit['cache'])
        if self.epsilon<self.epsilon_max:self.epsilon+=self.epsilon_increment
        self.learn_step_counter+=1
        if self.learn_step_counter%self.replace_target_iter==0:self._sync_global_target()
        return float(loss.detach())
