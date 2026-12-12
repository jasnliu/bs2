"""A learned, causal foreground selector with competition, singer-independent timbre memory and a rest state.
Temporal context is entirely left-sided. Filters start at zero without a listening period.
"""
import numpy as np
from scipy.signal import lfilter
from scipy.special import softmax,expit
from .role import P
REG=np.array_split(np.arange(len(P)),4)
class Context:
 def __init__(self):self.hist={}
 def ema(self,name,x,alpha):
  one=x.shape[0]==1;v=self.hist.get(name)
  if v is None:v=np.zeros(x.shape[1:],dtype='f')
  if one:y=(v*(1-alpha)+alpha*x[0])[None]
  else:y=lfilter([np.float32(alpha)],[np.float32(1),np.float32(alpha-1)],x,axis=0,zi=(v*(1-alpha))[None])[0]
  self.hist[name]=y[-1].copy()
  return y
 def features(self,f,w):
  # A shared pretrained encoder trained only on independent real/model instrument mixtures.
  z=np.maximum(0,((f-w['mean'])/w['std'])@w['A']+w['a'])
  h=np.maximum(0,z@w['B']+w['b']);y=h@w['C']+w['c'];pr=softmax(y[:,:,:5],axis=-1);lead=pr[:,:,1:]
  gl=lead.max(1);reg=np.concatenate([lead[:,r].max(1) for r in REG],axis=-1)
  loc=[f[:,:,[1,3,5,7,17,19,21,23,32,33,34,38,39,46,47,54,55,-1]],h,y,lead,
       self.ema('perfast',lead,.38),self.ema('permed',lead,.10)]
  scene=np.concatenate([gl,reg,self.ema('pastreg',reg,.12),self.ema('longreg',reg,.018)],axis=-1)
  return np.concatenate(loc+[np.broadcast_to(scene[:,None],(len(f),len(P),scene.shape[-1]))],axis=-1).astype('f')
class Scene:
 def __init__(self,modelpath):
  with np.load(modelpath,allow_pickle=False) as z:self.w={k:z[k] for k in z}
  self.ctx=Context()
 def forward(self,f,encoder):
  a=self.ctx.features(f,encoder);w=self.w
  a=np.maximum(0,((a-w['mean'])/w['std'])@w['A']+w['a']);a=np.maximum(0,a@w['B']+w['b'])
  return a@w['C']+w['c']
