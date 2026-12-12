"""Causal per-active-note release evidence. Never changes the attack list or consults the next attack in advance."""
from pathlib import Path
import numpy as np
from scipy.special import expit
from readyline.features import clock
from .evidence import RAW
WEIGHTS=Path(__file__).with_name('weights')
# raw: P(foreground pitch), strongest competitor, blank, +/-1 support, onset prob, 8 harmonics + 4 contrasts.
class Features:
    def __init__(self,start,pitch):self.start=start;self.pitch=pitch;self.count=0;self.sums=np.zeros(12,'d');self.peak=np.zeros(3,'f');self.prior=None
    def push(self,raw,t):
        if not len(raw):return np.empty((0,50),'f')
        h=raw[:,5:];profile=h.copy();profile[:,:8]-=profile[:,:8].mean(1,keepdims=True)
        count=np.arange(1,len(raw)+1)+self.count;mask=count<=6
        ref=(np.cumsum(np.where(mask[:,None],profile,0),axis=0,dtype='d')+self.sums)/np.minimum(count,6)[:,None]
        self.sums+=profile[mask].sum(0,dtype='d');diff=profile-ref.astype('f')
        lev=np.column_stack((raw[:,0],h[:,:8].mean(1),h[:,8:].mean(1)));peak=np.maximum.accumulate(np.vstack((self.peak,lev)),axis=0)[1:]
        self.peak=peak[-1].copy()
        if self.prior is None:self.prior=np.repeat(raw[:1],4,axis=0)
        prev=np.vstack((self.prior,raw));pr=prev[:len(raw)];self.prior=prev[-4:].copy()
        age=np.maximum(0,t-self.start)
        z=np.column_stack((raw,lev-peak,raw[:,0]-pr[:,0],lev[:,1]-pr[:,5:13].mean(1),lev[:,2]-pr[:,13:].mean(1),np.mean(abs(diff[:,:8]),axis=1),np.mean(abs(diff[:,8:]),axis=1),np.mean(abs(profile[:,:4]-ref[:,:4]),axis=1),np.clip(age,0,2),np.log1p(np.minimum(4,age)/.1),np.full(len(raw),(self.pitch-64)/16),diff,ref[:,:8],raw[:,0]-np.maximum(raw[:,1],raw[:,2])))
        self.count+=len(raw);return z.astype('f')
NFEATURE=50
def score(x,mode,net=None):
    if not len(x):return np.empty(0,'f')
    if mode=='activity':return x[:,0]
    if mode=='fingerprint':
        stay=x[:,0]+.20*x[:,3]*(1-x[:,0]);dist=x[:,23]+.45*x[:,24];return np.clip(stay-.85*np.maximum(0,dist-.105)+.36*x[:,18]+.10*x[:,19],0,1)
    return net(x)
class Net:
    def __init__(self,path):
        with np.load(path) as z:self.v=dict(z)
    def __call__(self,x):
        a=self.v;xx=np.clip((x[:,a['ix']]-a['mu'])/a['sd'],-7,7)
        return expit((np.tanh(xx@a['w1']+a['b1'])@a['w2']+a['b2'])[:,0])
class Release:
    """Hysteresis on source evidence. Timestamp start of confirmed loss, not its later confirmation time."""
    def __init__(self,cfg,sr,on,p):
        self.cfg=cfg;self.sr=sr;self.on=int(on);self.p=p;self.low=0;self.mark=None;self.finished=False;self.features=(OwnershipFeatures if cfg["mode"]=="ownership" else RichFeatures if cfg["mode"]=="rich_source" else Features)(on/sr,p)
    def step(self,raw,first,net):
        t=clock(first+np.arange(len(raw),dtype='d'));x=self.features.push(raw,t)
        return self.from_scores(t,score(x,self.cfg['mode'],net))
    def from_scores(self,t,s):
        if self.finished:return None
        c=self.cfg
        for u,pr in zip(t,s):
            if u<self.on/self.sr+c['minage']:continue
            if pr<c['threshold']:
                if not self.low:self.mark=float(u)
                self.low+=1
                if self.low>=c['confirm']:
                    self.finished=True
                    return max(self.on+1,int(round((self.mark+c['shift'])*self.sr)))
            else:self.low=0;self.mark=None
        return None
    def boundary(self,end):return max(self.on+1,int(end))

class RichFeatures(Features):
    """Anchor in the sounding body as well as the attack. Compare multiple harmonic windows causally."""
    def __init__(self,start,pitch):
        super().__init__(start,pitch);self.hist=None;self.body=np.zeros(12,'d');self.bw=0.
    def push(self,raw,t):
        x=super().push(raw,t)
        if not len(raw):return np.empty((0,87),'f')
        h=raw[:,5:];prof=h.copy();prof[:,:8]-=prof[:,:8].mean(1,keepdims=True)
        if self.hist is None:self.hist=np.repeat(raw[:1],12,axis=0)
        pre=np.vstack((self.hist,raw));self.hist=pre[-12:].copy()
        lag=pre[:len(raw)];av=(pre[4:4+len(raw)]+pre[6:6+len(raw)]+pre[8:8+len(raw)]+pre[10:10+len(raw)])*.25
        age=t-self.start;w=((age>=.024)&(age<=.135))*np.maximum(.065,raw[:,0])
        weight=self.bw+np.cumsum(w,dtype='d');body=(self.body+np.cumsum(prof*w[:,None],axis=0,dtype='d'))/np.maximum(.00001,weight[:,None])
        body=np.where(weight[:,None]>.01,body,prof);self.body+=(prof*w[:,None]).sum(0,dtype='d');self.bw+=float(w.sum())
        dif=(prof-body).astype('f');delta=h-av[:,5:]
        # Sustaining upper partials, flux after a rest vs a fresh piano transient, and movement of posterior.
        new=np.column_stack((dif,delta,raw[:,:5]-av[:,:5],raw[:,0]-lag[:,0],h[:,:8].mean(1)-lag[:,5:13].mean(1),np.minimum(0,delta[:,:8]).mean(1),np.maximum(0,delta[:,:8]).mean(1),np.mean(abs(dif[:,3:8]),1),np.max(abs(dif[:,:8]),1),np.mean(dif[:,:3],1),np.mean(dif[:,3:8],1)))
        return np.column_stack((x,new)).astype('f',copy=False)

from functools import lru_cache
@lru_cache(None)
def piano_bank():return np.load(WEIGHTS/'piano-prior.npy')
class OwnershipFeatures(RichFeatures):
    """Estimate how much of this note's harmonic envelope cannot be accounted for by piano alone."""
    def __init__(self,start,pitch):
        super().__init__(start,pitch);self.hsum=np.zeros(8,'d');self.hw=0.;self.pianos=piano_bank()[pitch-28]
    def push(self,raw,t):
        x=super().push(raw,t)
        if not len(raw):return np.empty((0,97),'f')
        amp=np.maximum(0,np.expm1(raw[:,5:13]*5.));y=amp/(1.e-6+np.linalg.norm(amp,axis=1,keepdims=True))
        age=t-self.start;w=((age>=.01)&(age<=.132))*np.maximum(.10,raw[:,0]);den=self.hw+np.cumsum(w,dtype='d')
        u=(self.hsum+np.cumsum(y*w[:,None],axis=0,dtype='d'))/np.maximum(den[:,None],.001)
        self.hsum+=(y*w[:,None]).sum(0,dtype='d');self.hw+=float(w.sum())
        u=np.where(den[:,None]>.01,u,y);u=(u/np.maximum(.0001,np.linalg.norm(u,axis=1,keepdims=True))).astype('f')
        p=self.pianos;hu=np.einsum('ij,ij->i',u,y)[:,None];py=y@p.T;hp=u@p.T
        # Least-squares coefficients for two unit templates, constrained to the nonnegative cone.
        aa=(hu-hp*py)/np.maximum(1e-4,1-hp*hp);bb=py-hp*aa
        ap=np.where(aa<0,0,np.where(bb<0,hu,aa));bp=np.where(aa<0,py,np.where(bb<0,0,bb))
        err=np.maximum(0,1-2*(ap*hu+bp*py)+ap*ap+bp*bp+2*ap*bp*hp);best=err.argmin(1);i=np.arange(len(y));a=ap[i,best];b=bp[i,best];er=err[i,best]
        pi=py.max(1);h=hu[:,0];extras=np.column_stack((a,b,a/np.maximum(.01,a+b),pi,h,er,1-pi*pi-er,1-h*h-er,h-pi,np.linalg.norm(y[:,3:],axis=1)))
        return np.column_stack((x,extras)).astype('f',copy=False)
