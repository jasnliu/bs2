"""Training-only weak supervision: human solo SECTIONS plus stem-derived AMT on independent overdubs.
No WJD or GuitarSet input. Manifest lists the exact files used. Never score these labels as ground truth.
"""
import argparse, hashlib, io, json, os, sys, zipfile
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy import signal
import soundfile as sf
import mido
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from bs2.role import R,W,H,P,batch_feats
D=ROOT/'data/train/raw/jazzsamba';D.mkdir(exist_ok=True,parents=True)
BASE='https://pnlong.github.io/jazzsamba-demo/';ZEN='https://zenodo.org/records/24626406/files/'
def fetch(url,p,md5=None):
 if not p.exists():
  tmp=p.with_suffix(p.suffix+'.part')
  with urlopen(url,timeout=90) as i,open(tmp,'wb') as o:
   while block:=i.read(1<<20):o.write(block)
  if md5 and hashlib.md5(tmp.read_bytes()).hexdigest()!=md5:raise ValueError('checksum '+str(p))
  os.replace(tmp,p)
 if md5 and hashlib.md5(p.read_bytes()).hexdigest()!=md5:raise ValueError('checksum '+str(p))
 return p
def midinotes(data):
 mf=mido.MidiFile(file=io.BytesIO(data));tt=0.;on={};out=[]
 for m in mf:
  tt+=m.time
  if m.type=='note_off' or m.type=='note_on' and not m.velocity:
   if m.note in on:out.append((on.pop(m.note),tt,m.note))
  elif m.type=='note_on':
   if m.note in on:out.append((on[m.note],tt,m.note))
   on[m.note]=tt
 return sorted(out)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--count',type=int,default=18);ap.add_argument('--name',default='jazz18');a=ap.parse_args()
 catalog=json.loads(fetch(BASE+'data/catalog.json',D/'catalog.json').read_text());z=zipfile.ZipFile(fetch(ZEN+'JazzSAMBA-async-derived.zip',D/'async-derived.zip','1bf48c3826090c6ea06bcc7397799ab0'))
 musicians={int(x['musician_id']):x['instrument'] for x in catalog['musicians']}
 out=ROOT/'data/train/derived'/a.name;out.mkdir(exist_ok=False);rng=np.random.default_rng(872);manifest=[]
 for row in [v for v in catalog['songs'] if v['protocol']=='async'][::2][:a.count]:
  slug=row['song_subdir_basename']
  ann=json.loads(fetch(BASE+row['annotations_url'],D/(slug+'.json')).read_text())
  audio=fetch(BASE+row['audio_url'],D/(slug+'.mp3'));y,s=sf.read(audio,dtype='float32',always_2d=True);y=y.mean(1)
  if s!=R:g=np.gcd(s,R);y=signal.resample_poly(y,R//g,s//g)
  sec=len(y)/R;parts=[];counts={};uncertain=0
  for section in ann['soloists']:
   kind=musicians[int(section['musician_id'])]
   if kind not in ('trumpet','saxophone_alto','saxophone_tenor','bass'):continue
   group=3 if kind=='bass' else 1;lo=float(section['start_time']);hi=min(sec,float(section['end_time']))
   nid=f'async/songs/{slug}/preferred/{kind}.transcribed.derived.mid'
   if nid not in z.namelist():continue
   notes=[(st,ed,p) for st,ed,p in midinotes(z.read(nid)) if lo<=st<hi and P[0]<=p<=P[-1]]
   if len(notes)<6:continue
   # A chunk starts with 0.3s real preceding context (not scored or used as a negative).
   for st in np.arange(lo,hi-1,3.7):
    en=min(hi,st+3.7);left=max(0,st-.3);segment=y[round(left*R):round(en*R)]
    f=batch_feats(segment);times=left+((np.arange(len(f))+1)*H-W/2)/R
    t=np.full(len(times),-1);at=np.zeros(len(times),int);overlap=np.zeros(len(times),bool)
    for t0,t1,p in notes:
     ix=(times>=t0)&(times<t1)
     overlap|=ix&(t>=0);t[ix]=p-P[0];at[(times>=t0)&(times<t0+.026)]=1
    usable=np.flatnonzero((times>=st)&~overlap);uncertain+=overlap.sum()
    if len(usable)<10:continue
    tt=[];pp=[];strength=f[:,:,17]+f[:,:,19]+.7*f[:,:,21]+.5*f[:,:,23]
    for k in rng.choice(usable,min(len(usable),85),replace=False):
     p=t[k];extra=[p,p-1,p+1,p-12,p+12] if p>=0 else []
     idx=np.unique(np.clip(np.r_[np.argpartition(strength[k],-7)[-7:],rng.integers(len(P),size=3),np.array(extra,dtype=int)],0,len(P)-1))
     tt.extend([k]*len(idx));pp.extend(idx)
    tt=np.asarray(tt);pp=np.asarray(pp);good=pp==t[tt]
    parts.append((f[tt,pp].astype('float16'),np.stack([good*group,good*at[tt]],axis=-1).astype('uint8')))
   counts[kind]=counts.get(kind,0)+len(notes)
  if parts:np.savez(out/(slug+'.npz'),x=np.concatenate([v[0] for v in parts]),y=np.concatenate([v[1] for v in parts]))
  manifest.append(dict(take=slug,url=BASE+row['audio_url'],sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),sections=counts,overlap_frames_skipped=int(uncertain)))
  (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(slug,counts,flush=True)
if __name__=='__main__':main()
