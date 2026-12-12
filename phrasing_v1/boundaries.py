"""Optional supplied meter/form. No onset snapping: boundary times only permit a timbre profile update."""
from collections import deque
from .decision import *
class BoundaryContext(Context):
    def __init__(self,boundaries):
        super().__init__();a=np.asarray(boundaries,dtype='d')
        if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or a[0]<0 or (np.diff(a)<=0).any():raise ValueError('expected increasing nonnegative boundary seconds')
        self.marks=a;self.idx=0;self.bank=[deque(maxlen=48) for _ in range(8)];self.prof=np.zeros((8,12),'f');self.trust=np.zeros(8,bool);self.anchor=-1000
    def enrich(self,z):
        out=super().enrich(z)
        for i,v in enumerate(z):
            fr=int(v[I]);p=int(v[PIT]);reg=min(6,p//10)+1;t=float(clock(fr));s=v[TIM:WIDTH]
            while self.idx<len(self.marks) and self.marks[self.idx]<=t:
                for k,bank in enumerate(self.bank):
                    if len(bank)>=2:
                        a=np.median(np.stack(bank),axis=0);self.prof[k]=.25*self.prof[k]+.75*a if self.trust[k] else a;self.trust[k]=True
                    bank.clear()
                self.idx+=1
            if self.trust[0]:
                g=np.abs(s-self.prof[0]).mean();out[i,LR]=g;out[i,LD]=np.abs(s-self.prof[reg]).mean() if self.trust[reg] else g
            if v[PEAK] and v[SCORE]>.78 and v[ACT]>.62 and fr-self.anchor>=6:
                for k in (0,reg):self.bank[k].append(s.copy())
                self.anchor=fr
        return out
