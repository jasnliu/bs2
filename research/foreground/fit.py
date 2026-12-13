"""Train CPU candidate heads. No access to validation/test labels."""
import argparse,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from readyline.features import clock
from foreground_v1.features import PROB
from foreground_v1.model import Memory,inputs
from phrasing_v1.observe import I,PIT,PEAK
from .panel import PRE,D,songs,read,write

def label(v,rr):
    t=clock(v[:,I].astype('d'))
    rt=np.array([r['t'] for r in rr]);rp=np.array([r['p'] for r in rr])
    end=np.maximum.accumulate(rt+[r['dur'] for r in rr])
    i=np.searchsorted(rt,t);prev=(i-1).clip(0,len(rr)-1);nxt=i.clip(0,len(rr)-1)
    near=np.where(abs(t-rt[prev])<abs(t-rt[nxt]),prev,nxt)
    err=abs(t-rt[near])
    same=(v[:,PIT]+28==rp[near])
    # Only one winner per reference. Valuable onsets with uncertain pitch still count.
    quality=.47*same+.24*v[:,PEAK]+.6*v[:,PROB]-err/.075
    best=np.full(len(rr),-10.);index=np.full(len(rr),-1)
    for j in np.flatnonzero(err<=.050):
        k=near[j]
        if quality[j]>best[k]:best[k]=quality[j];index[k]=j
    j=index[index>=0]
    y=np.zeros((len(v),3),'f')
    y[j,0]=np.where(same[j],.99,.73)
    # Auxiliary targets: unmistakable rest vs any solo activity, and pitch support.
    y[:,1]=(t>end[prev]+.045)&(t<rt[nxt]-.055)
    y[:,2]=(same&(err<.055))|((t<end[prev]+.025)&(v[:,PIT]+28==rp[prev]))
    return y

def load(arm,variants):
    xs=[];ys=[];ws=[]
    for variant in variants:
        for song in songs('train'):
            for r in song['solos']:
                k=r['key']
                ref=read(PRE/'derived'/(k+'.json'));lo,hi=ref['intervals'][0]
                z=np.load(D/'cache'/f'{k}-{variant}.npy')
                t=clock(z[:,I].astype('d'))
                valid=(t>=lo)&(t<hi)
                assert len(t)>0 and t.max()>hi-12,(k,t.max(),hi)
                xs.append(inputs(z,arm,Memory())[valid])
                yy=label(z[valid],ref['notes'])
                ys.append(yy)
                ws.append(np.full(len(yy),1 if variant=='train' else .65,'f'))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)

def train(arm,variants,seed,epochs):
    name=arm+('-mix' if len(variants)>1 else '')+'-'+str(seed)
    t0=time.time()
    np.random.seed(seed);torch.manual_seed(seed)
    x,y,w=load(arm,variants)
    print(name,x.shape,y.sum(0),round(time.time()-t0,2),flush=True)
    mu=x.mean(0,dtype='d').astype('f')
    sd=np.maximum(x.std(0,dtype='f'),.012)
    x-=mu;x/=sd;np.clip(x,-6,6,out=x)
    X,Y,W=map(torch.from_numpy,(x,y,w))
    net=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Dropout(.17),
                      nn.Linear(64,32),nn.SiLU(),nn.Dropout(.10),nn.Linear(32,3))
    optim=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02)
    weight=torch.tensor([1.,.50,.32])
    log=[]
    for e in range(1,epochs+1):
        if e==epochs*2//3:
            for g in optim.param_groups:g['lr']=.00085
        losses=[]
        for ix in torch.randperm(len(x)).split(1024):
            z=net(X[ix]+.03*torch.randn(len(ix),x.shape[1]))
            loss=(W[ix]*(F.binary_cross_entropy_with_logits(z,Y[ix],reduction='none')*weight).sum(1)).mean()
            optim.zero_grad(set_to_none=True);loss.backward();optim.step()
            losses.append(loss.item())
        log.append(float(np.mean(losses)))
        if e in (4,10,epochs):
            path=D/'fit'/f'{name}-e{e}.npz'
            pars=dict(mu=mu,sd=sd,arm=arm)
            for i,j in enumerate([0,3,6],1):
                pars['w'+str(i)]=net[j].weight.detach().numpy().T
                pars['b'+str(i)]=net[j].bias.detach().numpy()
            np.savez(path,**pars)
            print(name,e,round(log[-1],4),round(time.time()-t0,1),flush=True)
    write(D/'fit'/f'{name}.json',dict(arm=arm,seed=seed,examples=len(x),variants=variants,loss=log))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('arms',nargs='+')
    ap.add_argument('--seed',type=int,default=362)
    ap.add_argument('--epochs',type=int,default=18)
    ap.add_argument('--mix',action='store_true')
    a=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for arm in a.arms:train(arm, ['train','piano'] if a.mix else ['train'], a.seed, a.epochs)
