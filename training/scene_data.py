"""Dense context training frames; entire eval corpora excluded. Weak AMT targets on training-only JazzSAMBA."""
import sys,json,zipfile
from pathlib import Path
import numpy as np
from scipy import signal
import soundfile as sf
from mixtures import Bank,synth
from jazz import midinotes
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from bs2.role import R,W,H,P,batch_feats,Learner
from bs2.scene import Context
D=ROOT/'data/train/derived';raw=ROOT/'data/train/raw/jazzsamba';out=D/'scene';out.mkdir(exist_ok=False)
w=Learner(ROOT/'models/role-samba.npz').w;rng=np.random.default_rng(14782);bank=Bank(True);z=zipfile.ZipFile(raw/'async-derived.zip');hold=[];idx=0
def append(y,targets,attack,mask=None):
 global idx
 f=batch_feats(y);ct=Context().features(f,w);T=len(f)
 avail=np.flatnonzero(mask[:T]) if mask is not None else np.arange(T)
 if len(avail)==0:return
 ix=rng.choice(avail,min(len(avail),84),replace=False)
 hold.append((ct[ix].astype('e'),targets[:T][ix].astype('int16'),attack[:T][ix].astype('uint8')))
 if len(hold)==11:save()
def save():
 global idx
 if not hold:return
 np.savez(out/f'{idx:04d}.npz',**dict(zip(('x','t','a'),[np.concatenate(c) for c in zip(*hold)])))
 hold.clear();idx+=1
for j in range(420):
 y,t,g,at=synth(rng,bank);append(y,t,at)
save();print('synth files',idx,flush=True)
for r in json.loads((D/'jazz18/manifest.json').read_text()):
 slug=r['take'];ann=json.loads((raw/(slug+'.json')).read_text());y,s=sf.read(raw/(slug+'.mp3'),dtype='float32',always_2d=True);y=y.mean(1);g=np.gcd(s,R);y=signal.resample_poly(y,R//g,s//g)
 for sec in ann['soloists']:
  kind=sec['section'].removeprefix('solos-')
  name=f'async/songs/{slug}/preferred/{kind}.transcribed.derived.mid'
  if name not in z.namelist():continue
  notes=midinotes(z.read(name));lo=float(sec['start_time']);hi=min(len(y)/R,float(sec['end_time']))
  if hi-lo<2:continue
  starts=np.arange(lo,hi-1.7,3.3);rng.shuffle(starts)
  for start in starts[:14]:
   left=max(0,start-rng.choice([0.,.75,1.6]));end=min(hi,start+3.4);b=y[round(left*R):round(end*R)]
   times=left+((np.arange(1+len(b)//H)+1)*H-W/2)/R;t=np.full(len(times),-1);a=np.zeros_like(t);m=times>=start
   for st,ed,p in notes:
    if ed<left or st>end:continue
    valid=(times>=st)&(times<ed);m&=~(valid&(t>=0))
    if 0<=p-P[0]<len(P):t[valid]=p-P[0];a[(times>=st)&(times<st+.024)]=1
    else:m&=~valid
   append(b,t,a,m)
 print(slug,idx,flush=True)
save()
