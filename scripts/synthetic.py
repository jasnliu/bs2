"""Known synthetic event groupings: separate evidence from human ground truth and real microphones."""
import sys,json
from pathlib import Path
import numpy as np,soundfile as sf
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from bs2.io import process_file
from bs2.score import score
def main(profile,d):
 d.mkdir(exist_ok=False);rate=48000;rng=np.random.default_rng(7123);output={}
 for name,ref,breaks in [
    ('startup',[(0,70)],[(0,.30,70,70,0)]),
    ('reattack',[(.17,64),(.34,64),(.51,64)],[(.17,.32,64,64,0),(.34,.50,64,64,0),(.51,.73,64,64,0)]),
    ('slur',[(.14,62),(.41,67)],[(.14,.73,62,67,.41)]),
    ('scoop',[(.18,69)],[(.18,.68,66,69,-.030)]),
    ('settled_bend',[(.18,65),(.45,69)],[(.18,.73,65,69,.45)]),
    ('same_pitch_under_kit',[(.20,64),(.40,64),(.64,65)],[(.20,.35,64,64,0),(.40,.57,64,64,0),(.64,.82,65,65,0)]),
    ('solo_rest_with_comp',[(.12,69),(.87,72)],[(.12,.31,69,69,0),(.87,1.11,72,72,0)])]:
  dur=1.4;t=np.arange(round(dur*rate))/rate;y=np.zeros_like(t)
  for a,b,p,q,cut in breaks:
   tt=t[(t>=a)&(t<b)];g=np.minimum(1,(tt-a)/.004)*np.minimum(1,(b-tt)/.016)
   if cut<0:pitch=q+(p-q)*np.clip(1-(tt-a)/abs(cut),0,1)
   elif cut>0:
    span=.045 if name=='settled_bend' else .008
    pitch=p+(q-p)*np.clip((tt-(cut-span))/span,0,1)
   else:pitch=p+0*tt
   phase=2*np.pi*np.cumsum(440*2**((pitch-69)/12))/rate
   y[(t>=a)&(t<b)]+=.22*g*(np.sin(phase)+.64*np.sin(2*phase)+.39*np.sin(3*phase)+.16*np.sin(5*phase))
  if name=='same_pitch_under_kit':
   for a in np.arange(.10,1.2,.1):
    tt=t-a;mask=(tt>=0)&(tt<.12);y[mask]+=.40*np.exp(-tt[mask]/.023)*rng.normal(0,1,mask.sum())
  if name=='solo_rest_with_comp':
   for a in np.arange(.0,1.4,.20):
    tt=t-a;mask=(tt>=0)&(tt<.16)
    for p in (45,52,58):y[mask]+=.055*np.exp(-tt[mask]/.086)*np.sin(2*np.pi*440*2**((p-69)/12)*tt[mask])
  audio=d/(name+'.wav');sf.write(audio,y.astype('f'),rate,subtype='FLOAT');e,info=process_file(audio,profile)
  truth=[dict(t=t0,p=p,dur=min(.16,dur-t0)) for t0,p in ref];s=score(truth,e,[[0,dur]])
  output[name]=dict(ref=truth,events=e,joint=s['joint'],extras=s['extras'],misses=s['misses'],latency_ms=s['latency_ms'])
 (d/'result.json').write_text(json.dumps(output,indent=1))
 print([(k,v['joint'],len(v['ref']),v['extras']) for k,v in output.items()])
if __name__=='__main__':main(sys.argv[1],ROOT/'runs'/sys.argv[2])
