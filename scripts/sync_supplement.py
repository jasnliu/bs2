"""Private evaluation of recorded simultaneous ensembles. Onset/pitch labels are machine-derived:
do NOT pool these numbers with WJD, or use the AMT or section annotations in inference.
"""
import json,sys,io,os,zipfile,csv,time
from urllib.request import urlopen,Request
from pathlib import Path
import numpy as np,soundfile as sf
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'training'))
from jazz import fetch,midinotes
D=ROOT/'data/sync';D.mkdir(exist_ok=True);raw=D/'raw';raw.mkdir(exist_ok=True);dest=D/'derived';dest.mkdir(exist_ok=True)
# HTTP Range seek for publicly downloadable ZIPs; verify every response. Never download a multi-GB
# archive as a fallback or bypass any access control. ZIP CRC is checked when a member is read.
class Remote(io.RawIOBase):
 def __init__(self,url,n):self.url=url;self.n=n;self.pos=0
 def seekable(self):return True
 def seek(self,k,whence=0):
  self.pos=(self.n if whence==2 else self.pos if whence==1 else 0)+k;return self.pos
 def tell(self):return self.pos
 def read(self,n=-1):
  pos=self.pos;n=min(self.n-pos,self.n if n<0 else n)
  if n<=0:return b''
  req=Request(self.url,headers={'Range':f'bytes={pos}-{pos+n-1}'})
  with urlopen(req,timeout=90) as r:
   if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {pos}-{pos+n-1}/{self.n}':raise OSError('unexpected range response: '+str(r.headers))
   v=r.read(n)
  if len(v)!=n:raise OSError('truncated')
  self.pos+=n;return v
def main():
 B='https://pnlong.github.io/jazzsamba-demo/'
 cat=json.loads(fetch(B+'data/catalog.json',raw/'catalog.json').read_text());meta=json.loads(fetch('https://zenodo.org/api/records/24626406',raw/'record.json').read_text());fn='JazzSAMBA-sync-derived.zip';sz=next(f['size'] for f in meta['files'] if f['key']==fn)
 paths=[];names={int(m['musician_id']):m['instrument'] for m in cat['musicians']};zp=None
 for i in [54,71]:
  a=next(x for x in cat['songs'] if x['song_id']==i);slug=a['song_subdir_basename'];ann=json.loads(fetch(B+a['annotations_url'],raw/(slug+'.json')).read_text())
  au=fetch(B+a['audio_url'],raw/(slug+'.mp3'));y,s=sf.read(au,dtype='float32',always_2d=True);audio=dest/(slug+'.wav')
  if not audio.exists():sf.write(audio,y.mean(1),s,subtype='FLOAT')
  for sec in ann['soloists']:
   inst=names[int(sec['musician_id'])]
   if inst not in ('trumpet','saxophone_alto','saxophone_tenor','bass'):continue
   target=raw/(slug+'-'+inst+'.mid')
   if not target.exists():
    if zp is None:zp=zipfile.ZipFile(Remote(f'https://zenodo.org/records/24626406/files/{fn}',sz))
    members=[n for n in zp.namelist() if ('/'+slug+'/preferred/') in n and n.endswith('/'+inst+'.transcribed.derived.mid')]
    if len(members)!=1:raise ValueError(('member',slug,inst,members,[n for n in zp.namelist() if slug in n and '.mid' in n][:10]))
    target.write_bytes(zp.read(members[0]))
   lo,hi=float(sec['start_time']),float(sec['end_time']);notes=[dict(t=t,p=p,dur=ed-t) for t,ed,p in midinotes(target.read_bytes()) if lo<=t<hi]
   if not notes:continue
   # Polyphony in AMT could be bleed, a genuine double-stop, or a false octave. Never treat as certain
   # an extra pitched onset. Remove entire ambiguous time ranges (+50ms boundary), not just a pitch.
   bad=[]
   for k,x in enumerate(notes):
    for n in notes[k+1:]:
     if n['t']>=x['t']+x['dur']-.065:break
     if min(n['dur'],x['t']+x['dur']-n['t'])>.065:bad.append([max(lo,x['t']-.05),min(hi,max(x['t']+x['dur'],n['t']+n['dur'])+.05)])
   masks=[];cursor=lo
   for u,v in sorted(bad):
    if cursor<u:masks.append([cursor,u])
    cursor=max(cursor,v)
   if hi>cursor:masks.append([cursor,hi])
   key=slug+'-'+inst;js=dest/(key+'.ref.json');js.write_text(json.dumps(dict(intervals=masks,section=[lo,hi],notes=notes,ambiguous_seconds=(hi-lo)-sum(b-a for a,b in masks)),indent=1))
   paths.append(dict(key=key,split='held',audio=str(audio.relative_to(ROOT)),reference=str(js.relative_to(ROOT)),source=B+a['audio_url'],condition='synchronous studio mix (AMT reference only)'))
   print(key,len(notes),len(masks),flush=True)
 with (D/'weak.csv').open('w') as f:
  w=csv.DictWriter(f,paths[0]);w.writeheader();w.writerows(paths)
if __name__=='__main__':main()
