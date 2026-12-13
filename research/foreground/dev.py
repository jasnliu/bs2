"""Tuning on complete development songs only. No onset matching by pitch."""
import argparse
from functools import lru_cache
import numpy as np
from scipy.special import expit, logit
from foreground_v1.model import Classifier, PROB
from readyline.features import clock
from .panel import D, write
from .score import examples, gaps, match

@lru_cache(None)
def data():
    out=[]
    for idx,s,rr,lo,hi,ch in examples('val'):
        z=np.load(D/'cache'/f'{idx}-val.npy')
        # Decode from 0, not from the annotated start.
        t=np.round(clock(z[:,0].astype('d'))*48000)/48000
        rt=np.array([n['t'] for n in rr]);rp=np.array([n['p'] for n in rr])
        g=[v for v in gaps(rr) if v[3]>=.3-1e-9]
        gi,a,b,length=map(np.array,zip(*g))
        out.append((idx,z,t,(z[:,1]+28).astype(int),lo,hi,rt,rp,gi,a,b))
    return out

@lru_cache(5)
def infer(name):
    if name=='v1':return {idx:None for idx,*_ in data()}
    return {idx:Classifier(D/'fit'/(name+'.npz'))(z) for idx,z,*_ in data()}

def rank(name,prior,y,blend,rest):
    if name=='v1':return prior
    return expit((1-blend)*y[:,0]+blend*4*logit(np.clip(prior,.001,.999))-rest*expit(y[:,1]))

def dev(name,thresholds,blend=0.,rest=0.,custom=None):
    q=infer(name) if custom is None else custom
    ranks={idx:rank(name,z[:,PROB],q[idx],blend,rest) for idx,z,*_ in data()}
    rows=[]
    for th in thresholds:
        n=j=m=o=attacks=broken=returns=before=0
        for idx,z,t,p,lo,hi,rt,rp,gi,a,b in data():
            # Same greedy 5-hop lockout, on both parent peaks and transition proposals.
            last=-100
            v=[]
            for k in np.flatnonzero(ranks[idx]>=th):
                if z[k,0]>=last+5:
                    v.append(k);last=z[k,0]
            ii=np.asarray(v,int)
            ii=ii[(t[ii]>=lo)&(t[ii]<hi)]
            u=t[ii];pp=p[ii]
            pairs=match(rt,u);good=np.zeros(len(rt),bool)
            for i,k in pairs:good[i]=rp[i]==pp[k]
            n+=len(rt);o+=len(ii);j+=int(good.sum());m+=len(pairs)
            count=u.searchsorted(b)-u.searchsorted(a)
            attacks+=int(count.sum());broken+=int((count>0).sum())
            returns+=int(good[gi].sum());before+=int(good[gi-1].sum())
        rows.append(dict(name=name,threshold=float(th),blend=blend,rest=rest,joint=j,misses=n-m,
                         wrong=m-j,extras=o-m,attacks=attacks,broken=broken,returns_ok=returns,before=before))
    return rows

def show(rows):
    print('name   th  blend rest joint misses wrong extras attacks broken returns_ok before')
    for d in rows:print(' '.join(str(x) if type(x)!=float else str(round(x,3)) for x in d.values()),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('names',nargs='+')
    ap.add_argument('--blend',nargs='+',type=float,default=[0])
    ap.add_argument('--rest',nargs='+',type=float,default=[0])
    ap.add_argument('--th',nargs='+',type=float,default=[.25,.35,.45,.5,.55,.6,.65,.7])
    a=ap.parse_args()
    for n in a.names:
        rows=[]
        for blend in a.blend:
            for rest in a.rest:
                v=dev(n,a.th,blend,rest)
                show(v);rows+=v
        write(D/'dev'/f'{n}.json',rows)
