"""Causal decoder: stable pitch changes plus salient, separately articulated repeats."""
import numpy as np
from collections import deque
from scipy.special import expit,softmax
from bs2.engine import Event
from .features import P,clock,HOP,RATE
class Contour:
    def __init__(self,gate=.30,repeat=.68,prom=.12,hold=3):
        self.gate=gate;self.repeat=repeat;self.prom=prom;self.hold=hold;self.f=deque(maxlen=12);self.o=deque(maxlen=12)
        self.i=-1;self.state=-1;self.last=-10;self.lastp=-1;self.silent=0;self.idxs=deque(maxlen=12)
    def push(self,logit,ready):
        return self.step(softmax(np.r_[logit[0],0])[:-1],expit(logit[1]),ready)
    def step(self,f,o,ready):
        self.f.append(f);self.o.append(o);self.i+=1
        if len(self.f)<12:return []
        # Nominal transition at i-3; like the onset head, require actual supporting future frames.
        a=self.f;s=self.o;hold=self.hold
        v=sum(a[-k] for k in range(1,1+hold))/hold;p=int(v.argmax());strength=v[p]
        stable=strength>=self.gate and min(a[-k][p] for k in range(1,1+hold))>=self.gate*.60
        if not stable:
            self.silent+=1
            if self.silent>=3:self.state=-1
            return []
        self.silent=0;idx=self.i-3;rep=False
        if p!=self.state:
            self.state=p
            # Match the pitch transition to its attack when one is evident. A slur still gets a start.
            vals=[s[i][p] for i in range(-9,-1)];pos=int(np.argmax(vals))
            if max(vals)>.35 and max(vals)-min(vals)>.10:idx=self.i-8+pos
            else:
                k=-self.hold
                while k>=-8 and a[k][p]>.25:k-=1
                idx=self.i+k+2
        else:
            rep=True
            if s[-4][p]<self.repeat or s[-4][p]-min(s[-10][p],s[-8][p],s[-6][p])<self.prom:return []
            if any(s[-4][p]<=s[j][p] for j in (-7,-6,-5)) or any(s[-4][p]<s[j][p] for j in (-3,-2,-1)):return []
        t=float(clock(idx))
        if t<0 or t-self.last<(.070 if self.lastp==p else .04):return []
        self.last=t;self.lastp=p;return [Event(t,int(P[p]),float(ready))]
