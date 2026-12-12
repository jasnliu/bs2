"""One active solo note. An off is final, after acoustic loss or the next committed monophonic attack."""
from .model import Net,Release,WEIGHTS
from .evidence import Evidence,ROOT
import json
import numpy as np
PKG=__import__('pathlib').Path(__file__).resolve().parent
def config():
    return json.loads((PKG/'release.json').read_text())
class Stream:
    def __init__(self,sr,base,attack,release,role='auto',bounds=None):
        self.sr=sr;self.ev=Evidence(sr,base,attack,role,bounds);self.c=release
        self.net=Net(WEIGHTS/f"{base}-{release['mode']}.npz") if (release['mode'].startswith('learn_') or release['mode'] in ('rich_source','ownership')) else None
        self.active=None;self.id=0;self.pos=0;self.closed=False;self.lastoff=-1
    def _off(self,k,why,censored=False):
        a=self.active;self.active=None;k=int(k);n=k-a.on
        if n<=0 or k>self.pos:raise RuntimeError('invalid note offset')
        self.lastoff=k
        return dict(type='note_off',note_id=self.id,p=a.p,midi=[128,a.p,0],source_sample=k,onset_sample=a.on,offset_sample=k,t=k/self.sr,commit_sample=self.pos,rate=self.sr,reason=why,length_status='censored' if censored else 'estimated',duration_samples=None if censored else n,duration_s=None if censored else n/self.sr,rendered_duration_s=n/self.sr)
    def _consume(self,items):
        out=[]
        for v in items:
            if v[0]=='on':
                _,t,p,ready=v
                if self.active is not None:out.append(self._off(t,'next_attack'))
                if self.lastoff>t:raise RuntimeError('retroactive overlap')
                self.id+=1;self.active=Release(self.c,self.sr,t,p)
                out.append(dict(type='note_on',note_id=self.id,p=p,midi=[144,p,80],source_sample=t,onset_sample=t,t=t/self.sr,rate=self.sr,decision_s=ready,commit_sample=self.pos))
            elif self.active is not None:
                off=self.active.step(v[2],v[1],self.net)
                if off is not None:out.append(self._off(off,'acoustic_release'))
        return out
    def feed(self,x):
        if self.closed:raise RuntimeError('stream already finished')
        self.pos+=len(x);return self._consume(self.ev.feed(x))
    def finish(self,observed=None,why='stream_end'):
        if self.closed:return []
        self.closed=True
        if observed is not None:
            if observed<self.pos:raise ValueError('invalid terminal sample')
            self.pos=int(observed)
        out=self._consume(self.ev.tail())
        if self.active is not None:out.append(self._off(self.pos,why+'_censored',True))
        return out
class Blocks:
    def __init__(self,sr,base,attack,release,role='auto',bounds=None):
        self.s=Stream(sr,base,attack,release,role,bounds);self.q=max(1,round(.01*sr));self.buf=np.empty(0,'f');self.total=0
    def feed(self,x):
        x=np.asarray(x,'f')
        if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('finite mono audio required')
        self.total+=len(x);a=np.concatenate((self.buf,x));n=len(a)//self.q*self.q;self.buf=a[n:].copy()
        for i in range(0,n,self.q):yield from self.s.feed(a[i:i+self.q])
    def finish(self,why='stream_end'):return self.s.finish(self.total,why)
