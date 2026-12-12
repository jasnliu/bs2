"""Bounded-lookahead one-line note estimator. No Torch required for the stage model."""
from collections import deque
from pathlib import Path
import numpy as np,onnxruntime as ort
from scipy.special import expit,softmax
from bs2.engine import Event,RateConverter
from .features import RATE,HOP,W,P,C,FAMILIES,Frames,clock
ROOT=Path(__file__).resolve().parents[1];RADIUS=8;GROUP=4
WEIGHTS=ROOT/'models/readyline-v2.onnx'
class Runner:
    def __init__(self,path=WEIGHTS):
        op=ort.SessionOptions();op.intra_op_num_threads=1;op.inter_op_num_threads=1;op.log_severity_level=3
        self.session=ort.InferenceSession(str(path),sess_options=op,providers=['CPUExecutionProvider'])
    def run(self,frames,role):
        x=np.ascontiguousarray(frames.transpose(2,0,1)[None],dtype='f')
        return self.session.run(None,{'audio':x,'role':np.array([role],np.int64)})[0][0].transpose(1,0,2)
class Decoder:
    def __init__(self,threshold=.24,transition=False):
        self.threshold=threshold;self.transition=transition;self.buf=deque(maxlen=7);self.last=-10.;self.lastp=-1;self.idx=-1;self.stable=0;self.prev=-1
    def push(self,logit,ready):
        self.idx+=1
        fr,on=logit;prob=softmax(np.r_[fr,0.],axis=0)[:-1];self.buf.append((prob,on))
        if len(self.buf)<7:return []
        f=np.array([a for a,b in self.buf]);o=np.array([b for a,b in self.buf])
        # Use only three arrived frames after the candidate time. Mix activity with onset-head evidence.
        # A clear onset does not need a later note-off; repeated pitches can each trigger this peak.
        ave=(f[3]+f[4]+f[5])/3
        conf=expit(o[3])*(.48+.52*np.sqrt(ave));p=int(conf.argmax());peak=conf[p]
        series=expit(o[:,p]);t=float(clock(self.idx-3));fallback=False
        attack=peak>=self.threshold and series[3]>series[:3].max() and series[3]>=series[4:].max()
        q=int(ave.argmax())
        if self.transition and not attack and q!=self.prev and ave[q]>.60 and np.all(f[3:6,q]>.50) and (self.lastp!=q or t-self.last>.22):
            if expit(o[2:6,q]).max()<.39 and (f[:2,q].max()<.27):fallback=True;p=q
        self.prev=q if ave[q]>.38 else -1
        if (attack or fallback) and t>=0 and t-self.last>=.043 and not (fallback and t-self.last<.085):
            self.last=t;self.lastp=p;return [Event(t,int(P[p]),float(ready))]
        return []
class StageEngine:
    def __init__(self,sr,role='auto',model=WEIGHTS,threshold=.24,transition=False,group=GROUP,runner=None,future=RADIUS):
        self.conv=RateConverter(sr,RATE);self.fe=Frames();self.runner=Runner(model) if runner is None else runner
        self.role=FAMILIES.index(role);self.dec=Decoder(threshold,transition);self.cache=np.zeros((RADIUS,len(P),C),'f');self.n=0;self.group=group;self.future=future
        if not 0<=future<=RADIUS:raise ValueError("invalid lookahead")
    def feed(self,y):
        a=self.fe.push(self.conv.feed(y));self.cache=np.concatenate((self.cache,a));out=[]
        while len(self.cache)>=RADIUS+self.future+self.group:
            ctx=self.cache[:RADIUS+self.future+self.group]
            if self.future<RADIUS:ctx=np.concatenate((ctx,np.repeat(ctx[-1:],RADIUS-self.future,axis=0)))
            z=self.runner.run(ctx,self.role);self.n+=self.group;ready=(self.n+self.future)*HOP/RATE
            for frame in z[RADIUS:RADIUS+self.group]:out+=self.dec.push(frame,ready)
            self.cache=self.cache[self.group:]
        return out
def batched(runner,x,role,group=GROUP):
    """Reference-equivalent test-only vectorization. Only return frames the live adapter would commit."""
    last=max(0,((len(x)-RADIUS)//group)*group);left=np.zeros((RADIUS,len(P),C),'f')
    padded=np.concatenate((left,x));out=[]
    for i in range(0,last,256):
        n=min(256,last-i);out.append(runner.run(padded[i:i+n+2*RADIUS],role)[RADIUS:RADIUS+n])
    return np.concatenate(out) if out else np.zeros((0,2,len(P)),'f')
def probabilities(logits):
    f=softmax(np.pad(logits[:,0,:],((0,0),(0,1))),axis=1)[:,:-1];o=expit(logits[:,1,:]);return f,o
def decode_fast(logits,threshold,transition=False,group=GROUP):
    """Same local rule as Decoder.push; vectorized for evaluation. No later revision or EOF flush."""
    if len(logits)<7:return []
    f,o=probabilities(logits);i=np.arange(3,len(f)-3);ave=(f[i]+f[i+1]+f[i+2])/3
    score=o[i]*(.48+.52*np.sqrt(ave));p=score.argmax(1)
    ok=(score[np.arange(len(i)),p]>=threshold)
    for dt in (-3,-2,-1):ok&=o[i,p]>o[i+dt,p]
    for dt in (1,2,3):ok&=o[i,p]>=o[i+dt,p]
    q=ave.argmax(1);v=ave[np.arange(len(i)),q];s=np.where(v>.38,q,-1)
    prev=np.r_[-1,s[:-1]];change=(q!=prev)&(v>.60)
    for dt in (0,1,2):change&=f[i+dt,q]>.50
    for dt in (-3,-2):change&=f[i+dt,q]<.27
    for dt in (-1,0,1,2):change&=o[i+dt,q]<.39
    last=-10.;lastp=-1;events=[]
    for a in np.flatnonzero(ok|change) if transition else np.flatnonzero(ok):
        t=float(clock(i[a]));fb=not ok[a];pitch=int(q[a] if fb else p[a])
        if t<0 or t-last<.043 or fb and (t-last<.085 or lastp==pitch and t-last<=.22):continue
        last=t;lastp=pitch
        ready=(((int(i[a])+3)//group+1)*group+RADIUS)*HOP/RATE
        events.append(dict(t=t,p=int(P[pitch]),ready=ready))
    return events

class Confirmation:
    """Opt-in: wait eight additional arrived logit frames before confirming the attack pitch."""
    def __init__(self,dec):self.dec=dec;self.buf=deque(maxlen=9)
    def push(self,z,ready):
        self.buf.append(z)
        if len(self.buf)<9:return []
        x=self.buf[0].copy()
        x[0]=.65*x[0]+.35*np.max(np.stack([self.buf[i][0] for i in range(2,9)]),axis=0)
        return self.dec.push(x,ready)
def confirmed_logits(z):
    if len(z)<9:return z[:0].copy()
    x=z[:-8].copy()
    x[:,0]=.65*x[:,0]+.35*np.maximum.reduce([z[j:j+len(x),0] for j in range(2,9)])
    return x
