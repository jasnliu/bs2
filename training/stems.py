"""Training-only real bass/horn stems with randomized acoustic competition, including solo-alone and rests."""
import sys,zipfile,json,os,io,hashlib
from pathlib import Path
import numpy as np,soundfile as sf
from scipy import signal
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from sync_supplement import Remote
from jazz import midinotes
from bs2.role import R,H,W,P,batch_feats
D=ROOT/'data/train';raw=D/'raw/jazzsamba';out=D/'derived/stems';out.mkdir(exist_ok=False);bank=raw/'stems';bank.mkdir(exist_ok=True);z=None
mz=zipfile.ZipFile(raw/'async-derived.zip');rg=np.random.default_rng(4562);hold=[];idx=0;meta=[]
def emit(f,t,a,g):
 global idx
 T=len(f);sel=rg.choice(T,min(135,T),replace=False);strength=f[:,:,17]+f[:,:,19]+.7*f[:,:,21]+.5*f[:,:,23];tt=[];pp=[]
 for j in sel:
  if t[j]==-2:continue
  p=t[j];extra=[p,p-1,p+1,p-12,p+12] if p>=0 else []
  ix=np.unique(np.clip(np.r_[np.argpartition(strength[j],-8)[-8:],rg.integers(len(P),size=3),np.array(extra,dtype=int)],0,len(P)-1));tt.extend([j]*len(ix));pp.extend(ix)
 if not tt:return
 tt=np.asarray(tt);pp=np.asarray(pp);yes=pp==t[tt];hold.append((f[tt,pp].astype('e'),np.stack([yes*g,yes*a[tt]],axis=-1).astype('uint8')))
 if len(hold)>=22:save()
def save():
 global idx
 if hold:np.savez(out/f'{idx:04d}.npz',x=np.concatenate([v[0] for v in hold]),y=np.concatenate([v[1] for v in hold]));hold.clear();idx+=1
src=json.loads((D/'derived/jazz18/manifest.json').read_text())
for row in [src[i] for i in [0,3,4,6,7,10,13,16]]:
 slug=row['take'];ann=json.loads((raw/(slug+'.json')).read_text());ins=sorted({sec['section'].removeprefix('solos-') for sec in ann['soloists']} & {'bass','trumpet','saxophone_alto','saxophone_tenor'})
 sounds={}
 for pg in ins+['piano_left','drums_left']:
  member=f'async/songs/{slug}/preferred/{pg}.flac';fn=bank/(slug+'-'+pg+'.flac')
  if not fn.exists():
   if z is None:z=zipfile.ZipFile(Remote('https://zenodo.org/records/24626406/files/JazzSAMBA-async.zip',10762324672))
   tmp=fn.with_suffix('.part');tmp.write_bytes(z.read(member));os.replace(tmp,fn)
  x,s=sf.read(fn,dtype='float32',always_2d=True);x=x.mean(1);g=np.gcd(s,R);sounds[pg]=signal.resample_poly(x,R//g,s//g)
  meta.append(dict(member=member,sha256=hashlib.sha256(fn.read_bytes()).hexdigest()))
 for sec in ann['soloists']:
  pg=sec['section'].removeprefix('solos-')
  if pg not in ins:continue
  notes=midinotes(mz.read(f'async/songs/{slug}/preferred/{pg}.transcribed.derived.mid'))
  lo,hi=float(sec['start_time']),float(sec['end_time'])
  if hi-lo<4:continue
  for n in range(110 if pg=='bass' else 55):
   st=rg.uniform(lo,hi-3.3);end=st+3.3;t0=round(st*R);t1=round(end*R)
   lead=sounds[pg][t0:t1].copy();bg=np.zeros_like(lead);kind=rg.random();rms=lambda v:np.sqrt(np.mean(v*v))+.0001
   # Clean and mixture regimes in one training distribution. If the player rests, do
   # NOT divide by their incidental room noise; use the overall stem level as a floor.
   lev=max(rms(lead),.40*rms(sounds[pg][round(lo*R):round(hi*R)]),.0004)
   for other in sounds:
    if other==pg or kind<.24:continue
    xx=sounds[other][t0:t1]
    if len(xx)!=len(lead) or rms(xx)<.001 or ('saxophone' in other or other=='trumpet') and rg.random()<.65:continue
    db=rg.uniform(-12,7 if other=='drums_left' else 2);bg+=xx*lev/max(rms(xx),.004)*10**(db/20)
   side=rg.random()
   if side<.12:lead[:]=0
   y=lead+bg
   if rg.random()<.4:y=signal.sosfilt(signal.butter(2,rg.uniform(2300,9000),fs=R,output='sos'),y).astype('f')
   if rg.random()<.42:y=signal.sosfilt(signal.butter(2,rg.uniform(35,240),'high',fs=R,output='sos'),y).astype('f')
   y*=rg.uniform(.12,.85)/max(.0005,np.max(np.abs(y)));f=batch_feats(y);ts=st+((np.arange(len(f))+1)*H-W/2)/R
   t=np.full(len(ts),-1);a=np.zeros(len(ts),int)
   if side>=.12:
    for t0,t1,p in notes:
     if t1<st-.1 or t0>end+.05 or not P[0]<=p<=P[-1]:continue
     sel=(ts>=t0)&(ts<t1);old=sel&(t!=-1);t[sel]=p-P[0];t[old]=-2;a[(ts>=t0)&(ts<t0+.024)]=1
   emit(f,t,a,3 if pg=='bass' else 1)
 print(slug,idx,flush=True)
save();(out/'sources.json').write_text(json.dumps(meta,indent=1))
