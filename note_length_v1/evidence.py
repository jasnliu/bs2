"""Tap the unchanged parent reader. All evidence is bounded, per-source-frame, single pass."""
from pathlib import Path
import json,math
import numpy as np
from scipy.special import softmax,expit
from readyline.features import clock,P,RATE,HOP
from readyline.runtime import RADIUS
from phrasing_v1.runtime import Engine as Attacks
ROOT=Path(__file__).resolve().parents[1]
def parent_cfg(base,preset,roles=None):
    path=ROOT/'phrasing_v1/presets.json';d=json.loads(path.read_text())
    if d['base']!=base: # Only the cross-reader study uses this branch. Deployed siblings use local assets.
        path=ROOT.parent/base/'phrasing_v1/presets.json';d=json.loads(path.read_text())
    if d['base']!=base or preset not in d['presets']:raise ValueError((base,preset))
    return dict(base=base,cfg=d['presets'][preset],boundaries=roles)
def cent(i,sr):return np.rint(clock(np.asarray(i,dtype='d'))*sr).astype(np.int64)
class Tap:
    def __init__(self,runner):self.runner=runner;self.new=[]
    def run(self,x,role):
        z=self.runner.run(x,role);a=z[RADIUS:-RADIUS]
        f=softmax(np.pad(a[:,0],((0,0),(0,1))),axis=1);o=expit(a[:,1]);h=x[RADIUS:-RADIUS].copy()
        # store only bounded input-call evidence; never introduce a second acoustic inference.
        self.new.append((f,o,h));return z
def take(f,o,h,p):
    n=len(f);idx=p-28
    best=np.max(f[:,:-1],axis=1);second=np.partition(f[:,:-1],-2,axis=1)[:,-2];pval=f[:,idx]
    rival=np.where(pval==best,second,best)
    adj=np.maximum(f[:,max(idx-1,0)],f[:,min(idx+1,len(P)-1)])
    return np.column_stack((pval,rival,f[:,-1],adj,o[:,idx],h[:,idx,:])).astype('f',copy=False)
RAW=17
class Evidence:
    def __init__(self,sr,base,preset,role='auto',bounds=None):
        cfg=parent_cfg(base,preset,bounds);self.base=base;self.sr=sr
        self.eng=Attacks(sr,cfg,role);ob=self.eng.ob;self.lag=3
        if hasattr(ob,'ob'):ob=ob.ob;self.lag+=8
        self.tap=Tap(ob.runner);ob.runner=self.tap
        self.f=np.empty((0,len(P)+1),'f');self.o=np.empty((0,len(P)),'f');self.h=np.empty((0,len(P),12),'f');self.first=0;self.pitch=None;self.sample=0;self.laston=-1
    def feed(self,x):
        self.sample+=len(x);vs=self.eng.feed(x);new=self.tap.new;self.tap.new=[]
        if not new:
            assert not vs;return []
        f=np.concatenate([self.f,*[a for a,b,c in new]]);o=np.concatenate([self.o,*[b for a,b,c in new]]);h=np.concatenate([self.h,*[c for a,b,c in new]])
        tt=cent(np.arange(self.first,self.first+len(f)),self.sr);out=[];k=0
        def advance(j):
            nonlocal k
            if j<k:raise RuntimeError('nonmonotonic source watermark')
            if self.pitch is not None and j>k:out.append(('frames',self.first+k,take(f[k:j],o[k:j],h[k:j],self.pitch)))
            k=j
        for e in vs:
            t=round(e.t*self.sr);assert t>self.laston;self.laston=t
            advance(int(np.searchsorted(tt,t)));self.pitch=int(e.p);out.append(('on',t,int(e.p),float(e.ready)))
        # Earliest possible source timestamp of a NOT YET DECIDED attack after bounded refinement.
        # Old events may be reported late, but a released event must never overlap a later note-on.
        floor=int(cent(self.first+len(f)-self.lag,self.sr))-(math.ceil(.013*self.sr) if self.base=='bs4' else 0)
        advance(max(k,int(np.searchsorted(tt,floor))))
        self.f=f[k:].copy();self.o=o[k:].copy();self.h=h[k:].copy();self.first+=k
        return out
    def tail(self):
        if self.pitch is None or not len(self.f):return []
        out=[('frames',self.first,take(self.f,self.o,self.h,self.pitch))];self.first+=len(self.f);self.f=self.f[:0];self.o=self.o[:0];self.h=self.h[:0];return out
