"""Spend eight more actually arrived frames to measure the new candidate's sounding support."""
from .observe import *
EXTRA=8;FUTURE=3+EXTRA
class LongObserver:
    def __init__(self,ob):
        self.ob=ob;ob.capture_activity=True;self.sr=ob.sr;self.first=0;self.f=np.empty((0,len(P)),'f');self.queue=np.empty((0,WIDTH),'f')
    def ready(self,i):return self.ob.ready(int(i)+EXTRA)
    def feed(self,x):
        v=self.ob.feed(x);self.queue=np.concatenate((self.queue,v))
        if self.ob.arrived:self.f=np.concatenate([self.f,*self.ob.arrived])
        n=int(np.searchsorted(self.queue[:,I],self.first+len(self.f)-FUTURE)) if len(self.queue) else 0
        z=self.queue[:n];self.queue=self.queue[n:].copy();ii=z[:,I].astype(int)-self.first;p=z[:,PIT].astype(int)
        a=self.f[ii[:,None]+np.arange(2,FUTURE+1),p[:,None]];g=self.f[ii+FUTURE];g[np.arange(n),p]=0
        u=np.column_stack((z,a.mean(1),a[:,:4].mean(1),a[:,-4:].mean(1),a.min(1),np.cumprod(a>.28,axis=1).mean(1),a[:,-1]-a[:,0],g.max(1),a.std(1)))
        rem=max(0,len(self.f)-FUTURE-4);self.first+=rem;self.f=self.f[rem:].copy()
        return u.astype('f',copy=False)
