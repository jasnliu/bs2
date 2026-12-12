"""Private standalone bass-line and acoustic drum stress. Do not distribute the audio."""
import csv,io,hashlib,json,sys,zipfile,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,soundfile as sf
from scipy import signal
root=Path(__file__).resolve().parents[1];D=root/'data/bass';out=D/'derived'
def write_csv(f,rows):
 with f.open('w') as s:
  w=csv.DictWriter(s,rows[0]);w.writeheader();w.writerows(rows)
def rms(x):return max(.0001,np.sqrt(np.mean(x*x)))
def load_bass(z,i):
 e=ET.fromstring(z.read('annotation/%03d.xml'%i)).findall('.//event')
 notes=[dict(t=float(n.findtext('onsetSec')),dur=float(n.findtext('offsetSec'))-float(n.findtext('onsetSec')),p=int(n.findtext('pitch')) if n.findtext('expressionStyle')!='DN' else None,expression=n.findtext('expressionStyle')) for n in e]
 y,s=sf.read(io.BytesIO(z.read('audio/%03d.wav'%i)),dtype='float32',always_2d=True);return y.mean(1),s,notes
def main():
 out.mkdir(exist_ok=True,parents=True);raw=D/'raw/single-tracks.zip'
 with raw.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()=='c85540c664e8b13badd86880bacf11fa'
 z=zipfile.ZipFile(raw);zg=zipfile.ZipFile(root/'data/guitar/raw/audio_mono-mic.zip')
 drums,dr=sf.read(root/'data/guitar/raw/Drum_beat.ogg',dtype='float32',always_2d=True);drums=drums.mean(1)
 rows={k:[] for k in ('clean','drums','handoff') }
 for i in [2,4,8,10,15]:
  isdev=i in (2,4);gname='03_Jazz1-200-B' if isdev else ('05_Jazz1-130-D' if i==8 else '05_Jazz1-200-B')
  y,s,notes=load_bass(z,i);comp,cr=sf.read(io.BytesIO(zg.read(gname+'_comp_mic.wav')),dtype='float32');assert s==cr==dr
  guitar,_=sf.read(io.BytesIO(zg.read(gname+'_solo_mic.wav')),dtype='float32')
  gref=json.loads((root/'data/guitar/derived'/(gname+'.ref.json')).read_text())['notes']
  t_switch=len(guitar)/s
  for condition in rows:
   key=f'bass-{i:03d}';src=y.copy();ref=notes
   if condition=='handoff':
    # Do not pool this with independent performances. Guitar hands to bass while comp/kit continue.
    src=np.r_[guitar,y*(rms(guitar)/rms(y))];ref=gref+[dict(n,t=n['t']+t_switch) for n in notes]
   if condition!='clean':
    compv=np.resize(comp,len(src));kit=np.resize(drums,len(src))
    src+=rms(src)*(.63*compv/rms(compv)+1.413*kit/rms(kit))
   f=out/f'{key}-{condition}.wav';j=out/f'{key}-{condition}.ref.json'
   sf.write(f,src*.87/max(.001,np.max(abs(src))),s,subtype='FLOAT')
   j.write_text(json.dumps(dict(intervals=[[0,len(src)/s]],notes=ref,switch=t_switch if condition=='handoff' else None),indent=1))
   rows[condition].append(dict(key=key,split='dev' if isdev else 'held',audio=str(f.relative_to(root)),reference=str(j.relative_to(root)),source='Fraunhofer IDMT-SMT-BASS-SINGLE-TRACKS 2013; local controlled stress',condition=condition))
 for k,v in rows.items():write_csv(D/(k+'.csv'),v)
if __name__=='__main__':main()
