"""Research-only CPU HS-TasNet front end on a duplicated mono stream. Not shipped/required by bs2.
Use an installed local checkout and legally obtained model. Evaluates under explicit causal deadlines.
"""
import argparse,sys,os,time,json,csv,hashlib
from pathlib import Path
import numpy as np,soundfile as sf
from scipy import signal
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluate import summary
from bs2.score import score
from bs2.engine import Engine,RateConverter
ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--name',required=True);ap.add_argument('--group',type=int,choices=[1,2,3,4],default=2);ap.add_argument('--profile',default='line');ap.add_argument('--model-dir',default=str(ROOT.parent/'separation/hsTasNet'))
a=ap.parse_args();d=ROOT/'runs'/a.name;d.mkdir(exist_ok=False);hs=Path(a.model_dir)
sys.path.insert(0,str(hs));import torch
from hstasnet import Stream
from packed import read_packed,MODEL_SHA256
torch.set_num_threads(4);torch.set_num_interop_threads(1);w=read_packed(hs/'RT3S_model.zip')
group=a.group*512;res={};cache={}
for row in csv.DictReader(open(ROOT/a.manifest)):
 if row['split']!='dev':continue
 if row['audio'] not in cache:
  with sf.SoundFile(ROOT/row['audio']) as f:
   conv=RateConverter(f.samplerate,44100)
   model=Stream(w);eng=Engine(44100,a.profile);buf=np.zeros(0,'f');mix=np.zeros(512,'f');first=True;seen=0;last=0.;em=[];wall=[];cq=[]
   for b in f.blocks(256,dtype='float32',always_2d=True):
    start=time.perf_counter();buf=np.r_[buf,conv.feed(b.mean(1))];seen+=len(b);ev=[]
    while len(buf)>=group:
     inb=buf[:group];buf=buf[group:];y=model.push_many(np.stack([inb,inb],axis=1));mix=np.r_[mix,inb]
     cleaned=mix[:group]-.88*y[:,0,:].mean(1);mix=mix[group:]
     if first:cleaned=cleaned[512:];first=False
     ev+=eng.feed(cleaned)
    dt=time.perf_counter()-start;arrival=seen/f.samplerate;last=max(last,arrival)+dt
    if ev:em.extend(dict(asdict(e),ready=arrival,delivered=last) for e in ev)
    wall.append(dt);cq.append(last-arrival)
  cache[row['audio']]=em,wall,cq
 em,wall,cq=cache[row['audio']]
 ref=json.loads((ROOT/row['reference']).read_text());s=res[row['key']]=score(ref['notes'],em,ref['intervals'])
 (d/(row['key']+'.events.json')).write_text(json.dumps(dict(events=em,info=dict(elapsed_compute=sum(wall),queue_p95_ms=np.percentile(cq,95)*1000,model=MODEL_SHA256,group=a.group)),indent=1))
 print(row['key'],s['joint'],s['verified'],s['extras'],sum(wall),flush=True)
report=dict(command=sys.argv,definition='research-only duplicated mono; original minus 0.88 x drum estimate. Initial zero overlap removed, no EOF padding. 4 CPU threads; buffered input, both inference stages and queue included.',model=MODEL_SHA256,aggregate=summary(res.values()),by_take={k:summary([r]) for k,r in res.items()})
(d/'summary.json').write_text(json.dumps(report,indent=2));print(report['aggregate'],flush=True)
