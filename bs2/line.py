"""Joint causal decoder: class evidence, coherent low strings, a short-memory role prior, and localized attacks."""
import numpy as np
from collections import deque
from scipy import fft
from .engine import PITCH,N,Path,Event
from .ridge import measure,fine
from .role import W,R
# Energy *summed over* a small band around each partial, not one phase-sensitive FFT bin.
TAPER=np.hanning(640).astype('f');har=np.arange(1,9);freq=440*2**((PITCH[:,None]-69)/12)*har
offcent=np.clip(np.rint(440*2**((PITCH[:,None]-69)/12)*(har[None,:]+.48)*2048/R).astype(int),1,1020)
cent=np.clip(np.rint(freq*2048/R).astype(int),1,1020)
class Line:
 def __init__(self,lag,mode):
  from .tuning import Tuning
  self.tuning=Tuning();self.offset=0.
  self.lag=lag;self.mode=mode;self.dp=Path(lag);self.meta=deque(maxlen=lag+1);self.att=deque(maxlen=18)
  self.prev_valleys=deque(maxlen=4);self.past_m=deque(maxlen=5);self.prev_amps=deque(maxlen=4);self.previous=None;self.last_on=-10.;self.last_seen=-10.;self.source_energy=1e-6
  self.fam=np.ones(4)/4;self.color=None;self.pure_mem=0.;self.bass_mem=.25;self.range=60.;self.rangeseen=False
  self.last_attack=-10.;self.steady=0.;self.val=None
  # Modest note-change penalty suppresses brief accompaniment captures but allows slurs.
  self.dp.trans[1:,1:]*=1.17
 def step(self,eng,t,now):
  f,_=eng.role.features(eng.ring);from scipy.special import softmax,expit
  y=eng.role.forward(f);v=softmax(y[:,:5],axis=1)[:,1:];at=expit(y[:,5])
  g=eng.aux.forward(f);gv=softmax(g[:,:5],axis=1)[:,1:]
  mixmode=self.mode.startswith(('concert','tuned','select'))
  if mixmode:
   st=eng.studio.forward(f);v=.60*v+.40*softmax(st[:,:5],axis=1)[:,1:];at=.60*at+.40*expit(st[:,5])
  # GM has contrasting plucks not always represented in studio-supervised scores.
  typ=.77*v+.23*gv;typ[:,2]=np.maximum(.75*v[:,2],.95*gv[:,2])
  # The remembered family is evidence, not a gate. New soloists can take over immediately.
  s=typ@(.56+.44*self.fam/max(self.fam));spec,tone,timb,_,energy=eng.spec.step(eng.y,'voice')
  colors=timb/(np.linalg.norm(timb,axis=1,keepdims=True)+1e-7)
  sim=1 if self.color is None else np.clip(colors@self.color,.08,1.)
  q=np.log(np.maximum(.001,s))+.67*np.log(np.maximum(.035,spec*np.clip(.65+.64*tone,.65,1.18)))+.24*np.log(sim)
  rest=np.log(.40 if self.mode!='line-open' else .32);m,pure,quality=measure(eng.ring)
  if self.mode.startswith(('tuned','select')):self.offset=self.tuning.step(m)
  if mixmode:
   # Estimate the *role* of the lower line, not just whether a bassist is playing.
   # Studio-remix and broad GM pluck experts agree more reliably than a pitch floor.
   cand=np.maximum(v[:26,2],gv[:26,2]);low=np.max(cand*np.sqrt(np.maximum(.015,spec[:26])))
   upper=np.max(v[24:,:2]*np.sqrt(np.maximum(.015,spec[24:,None])))
   evidence=np.clip(.5+1.7*(low-upper),0,1);self.bass_mem=.947*self.bass_mem+.053*evidence
   allow=np.clip(.74*self.bass_mem+.26*evidence,0,1)
   if self.mode.startswith('select'):
    # Strong bass evidence needs no roster, but do not start following a previously
    # accompanying line from one ambiguous pluck. A high-scoring *new* voice may still enter.
    allow=np.clip((allow-.36)/.50,0,1)
    if self.rangeseen and self.range>52:allow*=.58+.42*evidence
    rest=np.log(.44)
   q[:26]+=.56*allow*np.sqrt(cand)
   # Suppress weak accompaniment pitches during pauses without demanding a listening period.
   if self.color is not None:q-=.14*(1-np.minimum(1,sim))*(1-np.clip(s,0,1))
  if self.mode.startswith('band'):
   from .band import from_mag
   low=from_mag(m,self.past_m)
   bass=np.maximum(v[:28,2],gv[:28,2]);high=np.max(np.maximum(v[25:,0],v[25:,1])*np.sqrt(np.maximum(.01,spec[25:])))
   # Make an additional bass proposal only when multiple harmonics and the competing
   # upper voices support that role. Stronger treble line or established horn can override it.
   confidence=(.44+.56*bass)*low**1.9*np.clip(spec[:28]*1.42,0,1)
   boost=np.clip(1.36-.92*high+.33*self.fam[2],.42,1.45)
   bscore=np.log(np.maximum(.0001,confidence*boost*.86))
   q[:28]=np.maximum(q[:28],bscore)
  if self.mode.startswith(('attack','swift')):
   # Loosen the silence threshold only for a plausible bass role, not for every piano or wind attack.
   conf=np.maximum(v[:27,2],gv[:27,2]);q[:27]+=.31*np.sqrt(conf)*(1 if self.mode.startswith('attack') else np.clip(1.35-1.2*np.max(v[27:,:2]),.1,1))
  self.pure_mem=.86*self.pure_mem+.14*max(0.,quality)
  if pure is not None and 20<pure<109 and quality>.78:
   i=int(np.clip(round(pure)-PITCH[0],0,N-1));purity=np.clip((quality-.78)/.17,0,1)
   q[i]=max(q[i],rest-.46+1.88*purity*np.clip((self.pure_mem-.35)/.40,0,1))
  # Adaptive energy relative to recent sources. Quieter clear attacks can still pass;
  # don't promote noise in the long fading tail of an isolated pluck.
  rms=np.sqrt(np.mean(eng.ring[-512:]**2));self.source_energy=max(rms,self.source_energy*.987)
  q-=np.clip(-np.log((rms+.00003)/(self.source_energy+.00003))-.95,0,2.5)*.56
  if energy<.04:q[:]=-22
  best=int(q.argmax())
  if q[best]>rest+.25:
   self.fam=.961*self.fam+.039*typ[best]/max(sum(typ[best]),.001)
   c=colors[best];self.color=c if self.color is None else .966*self.color+.034*c;self.color/=np.linalg.norm(self.color)+1e-6
  else:self.fam=.996*self.fam+.004*.25
  mag=abs(fft.rfft(eng.ring[-640:]*TAPER,2048));amps=(mag[cent-1]+mag[cent]+mag[cent+1])*(freq<R*.46)
  loud=np.sum(amps/np.sqrt(har)[None,:],axis=1)
  offamp=(mag[offcent-1]+mag[offcent]+mag[offcent+1])*(freq<R*.46)
  novelty=np.zeros(N);specific=np.zeros(N)
  if len(self.prev_amps)>=3:
   old=np.maximum(self.prev_amps[-2],self.prev_amps[-3]);floor=.009*max(.03,mag.max())+.002
   diff=np.log((amps+floor)/(old+floor))
   novelty=(np.clip(diff,0,2)*(amps/(amps+floor*3))).mean(1)
   if self.mode.startswith(('attack','swift','concert','tuned','select')):
    valleys=np.maximum(self.prev_valleys[-2],self.prev_valleys[-3])
    # Reject a broadband kit strike that grows equally at frequencies between the partials.
    rise=np.maximum(0,amps-old);noise=np.maximum(0,offamp-valleys)
    specific=(np.maximum(0,rise-.95*noise)/(old+rise+floor)).mean(1)
  self.prev_valleys.append(offamp);self.prev_amps.append(amps);self.att.append((now-320/R,novelty,loud,specific))
  self.meta.append((max(0.,t),at,m,pure,quality,q))
  j=self.dp.step(q,rest)
  if j is None:return []
  t,at,m,pure,quality,q=self.meta[0];fallback=False
  if j<0:
   if not self.mode.startswith(('attack','swift','concert','tuned','select')):return []
   hist=[(n,sp) for st,n,lv,sp in self.att if t-.015<=st<=t+.017]
   if not hist:return []
   en=np.maximum.reduce([n for n,sp in hist]);sp=np.maximum.reduce([sp for n,sp in hist]);k=int(np.argmax(q+np.log(np.maximum(.02,at))))
   # A clear pitched attack can still be delivered while several plausible pitches compete.
   if self.mode.startswith(('swift','concert','tuned','select')) and (sp[k]<.33 or max(typ[k])<.48):return []
   if self.mode.startswith('select') and (t-self.last_seen>.36 or at[k]<.82):return []
   if en[k]>.58 and sp[k]>.23 and at[k]>.68 and q[k]>rest-.32 and t-self.last_on>.08:j=k;fallback=True
   else:return []
  coarse=int(PITCH[j]);candidates=[]
  for _,_,mag,p,quality,_ in list(self.meta)[:3]:
   if p is not None and quality>.86 and (abs(p-coarse)<1.08 or j in (0,N-1) and abs(p-coarse)<8):candidates.extend([p,p,p])
   else:
    c=fine(mag,coarse)
    if c is not None:candidates.append(c)
  cont=coarse if not candidates else float(np.median(candidates))
  pitch=coarse
  if (j in (0,N-1) or abs(cont-coarse)>.58):pitch=int(np.floor(cont+.5))
  if self.mode.startswith(('tuned','select')) and len(candidates)>=2:
   cont-=self.offset;pitch=int(np.clip(np.floor(cont+.5),0,127))
  if self.previous is not None and abs(cont-self.previous)<.57 and t-self.last_seen<.08:pitch=self.previous
  history=[(st,n[j],lv[j],sp[j]) for st,n,lv,sp in self.att if t-.048<=st<=t+.022]
  edge=max(history,key=lambda x:x[1]) if history else (t,0.,0.,0.)
  when=max(0.,edge[0]-.008)
  if edge[1]<.25:when=t
  # Never turn repeated classifier rest/voiced flicker, or vibrato in one held note,
  # into a stream of reattacks. Require a *new localized spectral edge* for such a repeat.
  change=(pitch!=self.previous or t-self.last_seen>.125)
  repeated=(edge[1]>(.42 if at[j]>.40 else .62) and when-self.last_attack>.046 and when-self.last_on>.054)
  if self.mode.startswith(('attack','swift')):
   # For resolved upper partials, require harmonic-specific movement. An unusually deep
   # note-level amplitude dip can corroborate a reattack even when the transient is not bright.
   envs=[v for st,n,v,sp in history]
   deep=bool(envs and min(envs)<.30*max(envs))
   repeated=((edge[1]>.32 and deep and edge[3]>.10) or
             (edge[1]>(.40 if at[j]>.38 else .58) and edge[3]>(.15 if coarse<46 else .22)))
   repeated=repeated and when-self.last_attack>.042 and when-self.last_on>.051
   change=change or fallback
  if mixmode:
   # A repeated same pitch needs a localized rise in pitched partials rather than a
   # simultaneous wide-band drum strike. Fast reattacks can also show a deep dip.
   vals=[v for st,n,v,sp in history];deep=bool(vals and min(vals)<.24*max(vals))
   repeated=(repeated and (edge[3]>.16 or deep) or deep and edge[3]>.12 and edge[1]>.30 and when-self.last_on>.055 and when-self.last_attack>.043)
   change=change or fallback
  self.last_seen=t
  if (change or repeated) and when-self.last_on>.032:
   self.range=(.85*self.range+.15*pitch) if self.rangeseen else pitch;self.rangeseen=True
   self.previous=pitch;self.last_on=when;self.last_attack=when
   return [Event(float(when),pitch,now)]
  return []
