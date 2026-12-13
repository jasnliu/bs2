"""Optional release retraining/calibration experiment; only train partition audio."""
from concurrent.futures import ProcessPoolExecutor
import argparse, time
import numpy as np
import soundfile as sf
from readyline.features import clock,file_features
from readyline.runtime import Runner,batched,probabilities
from note_length_v1.model import OwnershipFeatures
from .cache import overlay
from .panel import D,PRE,songs,read

def group(key):
    dest=D/'offset'/(key+'.npy')
    if dest.exists():return
    k=int(key[1:]);rng=np.random.default_rng(100+k)
    if k%2:
        h=file_features(overlay(sf.read(PRE/'derived'/(key+'.wav'),dtype='float32')[0],k))
    else:h=np.load(PRE/'features'/(key+'.x.npy')).astype('f')
    f,o=probabilities(batched(Runner(),h,0));t=clock(np.arange(len(f)))
    best=np.max(f,axis=1);second=np.partition(f,-2,axis=1)[:,-2];blank=1-f.sum(1)
    items=[]
    for n in read(PRE/'derived'/(key+'.json'))['notes']:
        p=n['p'];j=p-28
        if not 0<=j<72:continue
        start=n['t']+np.clip(.014*rng.normal(),-.035,.035)
        end=n['t']+n['dur']
        ii=np.arange(*t.searchsorted([start,end+.15]))
        if len(ii)<5:continue
        tv=t[ii];pr=f[ii,j]
        raw=np.column_stack((pr,np.where(pr==best[ii],second[ii],best[ii]),blank[ii],
                             np.maximum(f[ii,max(j-1,0)],f[ii,min(j+1,71)]),o[ii,j],h[ii,j]))
        v=OwnershipFeatures(start,p).push(raw,tv)
        # Exclude initial frames and downweight distant, easy sustained frames.
        keep=(tv>=start+.03)&((abs(tv-end)<.10)|(rng.random(len(ii))<.24))
        y=np.clip(.5+(end-tv)/.030,0,1)
        items.append(np.column_stack((v,y)).astype('f')[keep])
    np.save(dest,np.concatenate(items))
    return sum(len(x) for x in items)

def train():
    import torch
    from torch import nn
    torch.manual_seed(917);torch.set_num_threads(1)
    x=np.concatenate([np.load(p) for p in sorted((D/'offset').glob('*.npy'))])
    print(x.shape,flush=True)
    y=torch.from_numpy(x[:,-1].copy()).view(-1,1);x=x[:,:-1].copy()
    mu=x.mean(0,dtype='d').astype('f');sd=np.maximum(x.std(0,dtype='d').astype('f'),.015)
    x-=mu;x/=sd;np.clip(x,-6,6,out=x)
    X=torch.from_numpy(x);model=nn.Sequential(nn.Linear(97,40),nn.Tanh(),nn.Linear(40,1))
    op=torch.optim.AdamW(model.parameters(),lr=.004)
    for e in range(9):
        if e==6:op.param_groups[0]['lr']=.001
        costs=[]
        for ix in torch.randperm(len(x)).split(2048):
            q=model(X[ix])
            loss=nn.functional.binary_cross_entropy_with_logits(q,y[ix])
            op.zero_grad(set_to_none=True);loss.backward();op.step()
            costs.append(loss.item())
        print(e,round(float(np.mean(costs)),4),flush=True)
    def arr(x):return x.detach().numpy()
    np.savez(D/'fit/offset.npz',ix=np.arange(97),mu=mu,sd=sd,w1=arr(model[0].weight).T,b1=arr(model[0].bias),
             w2=arr(model[2].weight).T,b2=arr(model[2].bias))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fit',action='store_true')
    if p.parse_args().fit:train()
    else:
        (D/'offset').mkdir(exist_ok=True)
        jobs=[s['key'] for u in songs('train') for s in u['solos']]
        with ProcessPoolExecutor(3) as ex:
            for i,n in enumerate(ex.map(group,jobs)):
                if i%20==0:print(i,n,flush=True)
