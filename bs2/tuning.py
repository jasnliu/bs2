"""Conservative online *fractional* ensemble tuning. Never infers a key or transposes a take."""
import numpy as np
from .role import R
class Tuning:
 def __init__(self):self.vector=0j;self.mass=0.;self.samples=0;self.offset=0.
 def step(self,mag):
  m=mag[1:-1];js=np.flatnonzero((m>mag[:-2])&(m>=mag[2:])&(m>.055*max(.02,m.max())))+1
  js=js[(js>35)&(js<470)]
  if len(js)<3:return self.offset
  k=js[np.argsort(mag[js])[-12:]];a,b,c=np.log(np.maximum(1e-9,np.stack([mag[k-1],mag[k],mag[k+1]])))
  frac=np.clip(.5*(a-c)/(a-2*b+c-1e-10),-.5,.5);p=69+12*np.log2(((k+frac)*R/4096)/440.)
  weights=np.sqrt(mag[k]);v=np.sum(weights*np.exp(2j*np.pi*p))/weights.sum()
  self.vector=.989*self.vector+.011*v;self.mass=.989*self.mass+.011;self.samples+=1
  if self.samples>=16 and abs(self.vector)/self.mass>.48:
   target=np.angle(self.vector)/(2*np.pi)
   if abs(target)<.42:self.offset=.94*self.offset+.06*np.clip(target,-.35,.35)
  return self.offset
