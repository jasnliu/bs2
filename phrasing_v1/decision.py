"""Audio-only foreground memory and duration-aware attack decisions. NumPy + SciPy at runtime."""
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from .observe import *
BASE_T={'bs2':.73,'bs4':.68}
# Additional columns after the raw acoustic observation.
LD,LR,FD,FR,AGE,SAME,STEP,LGAP,RATECTX=range(WIDTH,WIDTH+9)
class Context:
    """Compare instrument fingerprints, not note names. Maintain local and optional unchanging exemplars."""
    def __init__(self):
        self.n=np.zeros(8,int);self.local=np.zeros((8,12),'f');self.fixed=self.local.copy()
        self.last=-10000;self.p=-100;self.gap=.21
    def enrich(self,z):
        out=np.empty((len(z),9),'f')
        for i,v in enumerate(z):
            fr=int(v[I]);p=int(v[PIT]);reg=min(6,p//10)+1;s=v[TIM:WIDTH]
            # Global prototype backs off register-specific timbre until it has enough confident anchors.
            def dist(cent):
                if self.n[0]<3:return .18,.18
                g=np.abs(s-cent[0]).mean();a=np.abs(s-cent[reg]).mean() if self.n[reg]>=3 else g
                return a,g
            dt=(fr-self.last)*HOP/RATE;l,g=dist(self.local);a,b=dist(self.fixed)
            out[i]=[l,g,a,b,min(dt,1.),float(p==self.p),min(abs(p-self.p),24)/12,min(self.gap,1.),min(dt/max(.06,self.gap),3)]
            if v[PEAK] and v[SCORE]>.78 and v[ACT]>.62 and fr-self.last>=6:
                for k in (0,reg):
                    n=self.n[k];self.n[k]+=1
                    self.local[k]+=(s-self.local[k])/min(n+1,7)
                    if n<10:self.fixed[k]+=(s-self.fixed[k])/(n+1)
                if dt<1.2:self.gap+=.16*(dt-self.gap)
                self.last=fr;self.p=p
        return np.column_stack((z[:,:WIDTH],out,z[:,WIDTH:]))
def logodds(x):return logit(np.clip(x,.012,.988))
def hand(z,c):
    # Supporting acoustic duration of the incumbent pitch, including under a competing attack.
    old=z[:,OLDLEN]**.5*z[:,OLDPRE]
    repeat=z[:,OLDSAME]*z[:,MINPRE]*np.maximum(0,1-1.3*z[:,PROM])*(.3+.7*np.minimum(z[:,NEWLEN]*2,1))
    clash=(1-z[:,OLDSAME])*z[:,OLDNOW]*(1-z[:,ACT])
    new=(1-z[:,OLDSAME])*np.maximum(0,z[:,ACT]-z[:,PRE])*np.maximum(0,z[:,TAIL]-.25)
    d=.55*new-1.75*old*(repeat+1.4*clash)+.18*(z[:,TAIL]-z[:,ACT])
    ctx=z[:,LD]*.7+z[:,LR]*.3 if c.get('memory','adaptive')=='adaptive' else z[:,FD]*.7+z[:,FR]*.3
    mem=np.clip((.22-ctx)*3.0,-1.6,.55)
    return logodds(z[:,SCORE])+c.get('duration',0)*d+c.get('context',0)*mem
def model_features(z,arm):
    # No absolute recording time, identity, song, annotation, family or shift. All columns are causal.
    ix=[PIT,PEAK,TRANS,SCORE,ON,PROM,ACT,RIVAL,FLUX,SHARP]
    if arm in ('duration','both','both-fixed','shortspan','long'):ix.extend([PRE,MINPRE,OLDPRE,OLDNOW,OLDLEN,NEWLEN,DROP,OLDSAME,MOVE,TAIL,AGE,SAME,STEP,LGAP,RATECTX])
    if arm in ('context','both','both-fixed','shortspan','long'):
        ix+=list(range(TIM,WIDTH))+([FD,FR] if arm=='both-fixed' else [LD,LR])
    if arm=='long':ix+=list(range(WIDTH+9,WIDTH+9+8))
    return z[:,ix].astype('f',copy=False)
class Net:
    def __init__(self,path):self.w=dict(np.load(path))
    def __call__(self,z,arm):
        a=self.w;x=np.clip((model_features(z,arm)-a['mu'])/a['sd'],-6,6)
        h=np.tanh(x@a['w1']+a['b1']);return h@a['w2']+a['b2']
def scores(z,c,net=None):
    # Probability-like score used for ranking, not an externally calibrated confidence claim.
    if c['round']==1:return expit(hand(z,c))
    y=net(z,c['arm']);prior=logodds(z[:,SCORE])
    return expit(c['blend']*(y[:,0]-c.get('hold',0)*expit(y[:,1]))+(1-c['blend'])*prior)
class Decide:
    def __init__(self,c,net=None):
        self.c=c;self.net=net;self.ctx=Context();self.last=-999
    def push(self,obs):
        z=self.ctx.enrich(obs);s=scores(z,self.c,self.net);return self.take(z,s)
    def take(self,z,s):
        ok=(z[:,PEAK]!=0)|(self.c.get('recover',False)&(z[:,TRANS]!=0))
        keep=[]
        for i in np.flatnonzero(ok&(s>=self.c['threshold'])):
            fr=int(z[i,I]); # five hops = 49.9 ms; four is below the original .043 s lockout.
            if fr-self.last<5:continue
            self.last=fr;keep.append(i)
        return z[keep]
def events(z,sr=48000,refine=0):
    ts=np.maximum(0,clock(z[:,I].astype('d'))+refine*z[:,SHIFT]);ts=np.rint(ts*sr)/sr
    return [dict(t=float(t),p=int(v[PIT])+28) for t,v in zip(ts,z)]
