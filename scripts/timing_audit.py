"""Independent label/clock diagnostics. No extraction predictions or MIDI are read. Do not auto-retune labels."""
from pathlib import Path
import csv,sqlite3,sys,json
import numpy as np,soundfile as sf
from scipy import fft
root=Path(__file__).resolve().parents[1];c=sqlite3.connect(root/'data/wjd/raw/wjazzd.db');o=[]
for r in csv.DictReader(open(root/'data/wjd/manifest.csv')):
 dbid=int(r['melid']);scale,off=map(float,[r['wjd_to_clip_scale'],r['wjd_to_clip_shift_s']])
 rf=json.loads((root/r['reference']).read_text());lo,hi=rf['intervals'][0];audio=root/r['audio'];y,s=sf.read(audio,dtype='float32')
 timing=list(csv.DictReader(open(audio.with_name(audio.stem+'_timing.csv'))))
 q=np.array([float(x['quarter_s']) for x in timing]+([float(timing[-1]['next_quarter_s'])] if timing else []))
 q=q[(q>=lo)&(q<hi)];beat=np.array([v[0]*scale+off for v in c.execute('select onset from beats where melid=? order by onset',(dbid,))]);beat=beat[(beat>=lo)&(beat<hi)]
 err=[min(abs(t-q)) for t in beat] if len(q) else [];pulse=np.median(np.diff(q))/np.median(np.diff(beat)) if len(q)>1 and len(beat)>1 else None
 tuning=[];dec=[]
 for t,p,d,mod in c.execute('select onset,pitch,duration,f0_mod from melody where melid=? order by onset',(dbid,)):
  t=t*scale+off;d*=scale
  if not lo<=t<hi or t+d>len(y)/s or d<.075:continue
  # Search over cents relative to the WJD pitch. Multiple resolved partials must agree at
  # two different positions on the held note. Reject unresolved data instead of relabelling.
  hz=440*2**((p-69)/12);cents=np.linspace(-120,120,121);nfft=16384;est=[]
  for tt in (t+d*.40,t+d*.62):
   size=min(4096,round(s*max(.045,min(.09,d*.58))));k=round(tt*s);w=y[max(0,k-size//2):min(len(y),k+(size-size//2))];mag=abs(fft.rfft(w*np.hanning(len(w)),nfft));bins=np.arange(len(mag));votes=[]
   for h in range(1,10):
    if h*hz>=s*.41 or h*hz<250:continue
    xx=h*hz*2**(cents/1200)*nfft/s;v=np.interp(xx,bins,mag);j=v.argmax()
    if 2<j<len(xx)-3 and v[j]>2.1*min(v[0],v[-1]) and v[j]>.02*max(mag):votes.append(cents[j])
   if len(votes)>=3 and np.median(abs(votes-np.median(votes)))<=14:est.append(np.median(votes))
  if len(est)==2 and abs(est[0]-est[1])<=20:
   residual=float(np.median(est));tuning.append(residual);dec.append({'t':t,'wjd_pitch':p,'mod':mod,'cents':residual})
 def med(a):return round(float(np.median(a)),2) if len(a) else None
 o.append(dict(key=r['key'],mapped_beats=len(beat),detected_quarters=len(q),median_period_ratio=round(float(pulse),3) if pulse else None,median_nearest_quarter_ms=med(np.array(err)*1000),first_mapped_beat=round(beat[0],4) if len(beat) else None,first_detected_quarter=round(q[0],4) if len(q) else None,qualified_held_notes=len(tuning),median_cents=med(tuning),large_deviations=dec))
(root/'runs/timing-audit.json').write_text(json.dumps(o,indent=1))
for r in o:print(r['key'],r['median_period_ratio'],r['median_nearest_quarter_ms'],r['qualified_held_notes'],r['median_cents'])
