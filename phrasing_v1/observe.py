"""Incremental bounded-window acoustic observations. No model labels, score, end-of-file flush or chart."""
from pathlib import Path
import math
import numpy as np
from scipy.special import expit,softmax
from readyline.runtime import Runner,RADIUS,GROUP
from readyline.features import Frames,RATE,HOP,C,P,FAMILIES,clock
from bs2.engine import RateConverter
# Each observation carries one candidate pitch. Columns after SHIFT are its harmonic fingerprint.
I,PIT,PEAK,TRANS,SCORE,ON,PROM,ACT,RIVAL,PRE,MINPRE,OLDPRE,OLDNOW,OLDLEN,NEWLEN,DROP,OLDSAME,MOVE,TAIL,FLUX,SHARP,SHIFT=range(22)
TIM=22;WIDTH=TIM+12;HIST=32
def batch(f,o,h,begin,end,origin):
    if end<=begin:return np.empty((0,WIDTH),'f')
    a=np.arange(begin,end);ave=(f[a]+f[a+1]+f[a+2])/3
    conf=o[a]*(.48+.52*np.sqrt(ave));p=conf.argmax(1);q=ave.argmax(1);r=np.arange(len(a))
    base=(conf[r,p]>=.20)
    for k in (-3,-2,-1):base&=o[a,p]>o[a+k,p]
    for k in (1,2,3):base&=o[a,p]>=o[a+k,p]
    # Independent recovery stream: a clearly supported new pitch emerges, not an offset timer.
    ac=ave[r,q];past=(f[a-1,q]+f[a,q]+f[a+1,q])/3
    trans=(ac>=.52)&(past<.52)&(np.minimum(f[a+1,q],f[a+2,q])>.44)&(f[a-3,q]<.42)
    ii,jj=np.nonzero(np.stack((base,trans&(~base|(q!=p))),axis=1))
    if not len(ii):return np.empty((0,WIDTH),'f')
    rr=a[ii];pp=np.where(jj==0,p[ii],q[ii]);ar=np.arange(len(rr))
    def cnt(v,threshold):return (np.cumprod(v>threshold,axis=1)).sum(1)/HIST
    avg=ave[ii,pp];g=ave[ii].copy();g[ar,pp]=0;rival=g.max(1)
    off=lambda n:np.arange(n)
    prev=f[rr[:,None]-np.arange(3,11)].mean(1);old=prev.argmax(1)
    oldnow=ave[ii,old];b=f[rr[:,None]-off(HIST),pp[:,None]];cb=f[rr[:,None]-3-off(HIST),old[:,None]]
    oldlen=cnt(cb,.28);newlen=cnt(b,.28)
    pre=b[:,2:9].mean(1);pm=b[:,2:9].min(1);op=prev[ar,old];tail=f[rr+3,pp]
    prior=o[rr[:,None]-np.arange(1,4),pp[:,None]].min(1);prom=o[rr,pp]-prior
    near=(h[rr+1,pp]+h[rr+2,pp]+h[rr+3,pp])/3
    earlier=h[rr-3,pp];flux=np.mean(np.maximum(0,near[:,:8]-earlier[:,:8]),axis=1)
    tim=near.copy();tim[:,:8]-=tim[:,:8].mean(1,keepdims=True)
    return np.column_stack((rr+origin,pp,jj==0,(jj==1)|(trans[ii]&(pp==q[ii])),conf[ii,pp],o[rr,pp],prom,avg,rival,pre,pm,op,oldnow,oldlen,newlen,op-oldnow,old==pp,np.abs(old-pp)/12,tail,flux,near[:,8:].mean(1),np.zeros(len(rr)),tim)).astype('f')
class Observer:
    """Batched and 10-ms feeds use the same groups, source clock and actually arrived +3 logit frames."""
    def __init__(self,sr,role='auto',model=None,wave=None,refiner=None):
        self.sr=sr;self.runner=Runner(model) if model else Runner();self.conv=RateConverter(sr,RATE);self.fe=Frames();self.role=FAMILIES.index(role);self.wave=wave;self.refiner=refiner
        self.buf=np.zeros((RADIUS,len(P),C),'f');self.f=np.zeros((HIST+3,len(P)),'f');self.o=self.f.copy();self.h=np.zeros((HIST+3,len(P),C),'f')
        self.origin=-len(self.f);self.next=3;self.samples=0;self.raw=np.empty(0,'f');self.front_h=round(sr*.01) if wave else 0
    def ready(self,i):
        t=(((int(i)+3)//GROUP+1)*GROUP+RADIUS)*HOP/RATE
        return (math.ceil(t*self.sr/self.front_h-1e-9)+2)*self.front_h/self.sr if self.front_h else t
    def feed(self,x):
        x=np.asarray(x,'f')
        if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('finite mono audio required')
        y=self.wave.feed(x)[1] if self.wave else x
        self.buf=np.concatenate((self.buf,self.fe.push(self.conv.feed(y))));n=max(0,(len(self.buf)-2*RADIUS)//GROUP*GROUP)
        res=[]
        if getattr(self,"capture_activity",False):self.arrived=[]
        for a in range(0,n,160):
            k=min(n-a,160);z=self.runner.run(self.buf[a:a+k+2*RADIUS],self.role)[RADIUS:RADIUS+k]
            f=softmax(np.pad(z[:,0],((0,0),(0,1))),axis=1)[:,:-1];o=expit(z[:,1]);h=self.buf[a+RADIUS:a+RADIUS+k]
            if getattr(self,"capture_activity",False):self.arrived.append(f)
            self.f=np.concatenate((self.f,f));self.o=np.concatenate((self.o,o));self.h=np.concatenate((self.h,h))
            end=len(self.f)-3;res.append(batch(self.f,self.o,self.h,self.next-self.origin,end,self.origin))
            self.next=self.origin+end;drop=max(0,end-(HIST+3))
            self.f=self.f[drop:].copy();self.o=self.o[drop:].copy();self.h=self.h[drop:].copy();self.origin+=drop
        self.buf=self.buf[n:].copy()
        z=np.concatenate(res) if res else np.empty((0,WIDTH),'f')
        if self.refiner:
            b=np.concatenate((self.raw,x));start=self.samples-len(self.raw);self.samples+=len(x)
            for v in z:
                i=v[I];t=float(clock(int(i)));end=min(len(b),round(self.ready(i)*self.sr)-start)
                v[SHIFT]=self.refiner(b[:end],self.sr,round(t*self.sr)-start,int(v[PIT])+28)
            self.raw=b[-round(.65*self.sr):].copy()
        return z[z[:,I]>=4] # first nonnegative candidate on the feature clock is i=4
