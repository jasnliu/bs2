import argparse,sys,json,time,csv
from collections import defaultdict
from pathlib import Path
from dataclasses import asdict
import numpy as np,soundfile as sf
from snapshot import ROOT,DATA
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from bs2.score import score
from bs2.io import process_file
from bs2.engine import Engine
from evaluate import summary
from readyline.runtime import Runner,StageEngine,batched,decode_fast
from readyline.features import file_features,FAMILY,FAMILIES
from readyline.transport import process
from contour_val import events as contour_events
def fast(runner,y,role,cfg):
    x=file_features(y);z=batched(runner,x,FAMILIES.index(role))
    if cfg.get('decoder')=='contour':
        from readyline.features import HOP,RATE
        ev=contour_events(z,**cfg['params']);return [dict(t=t,p=p,ready=((i//4+1)*4+8)*HOP/RATE) for t,p,i in ev]
    return decode_fast(z,cfg['threshold'],cfg.get('transition',False))
def tune(a):
    runner=Runner(a.weights);rows=[r for r in json.loads((DATA/'panel.json').read_text()) if r['split']=='val'];res=defaultdict(lambda:np.zeros(4,int))
    out=ROOT/'runs'/a.name;out.mkdir(exist_ok=False)
    for r in rows:
        d=DATA/'stress'/r['key'];y,sr=sf.read(d/'p12.wav',dtype='f');ref=json.loads((d/'ref.json').read_text());x=file_features(y)
        for cue in ('auto',r['family']):
            z=batched(runner,x,FAMILIES.index(cue))
            for th in (.36,.48,.56,.62,.68,.73,.78,.83):
                e=decode_fast(z,th);s=score(ref['notes'],e,ref['intervals']);k=f'{"auto" if cue=="auto" else "cue"}:{th}:False';res[k]+=[s['joint'],s['verified'],s['extras'],s['matched']+s['extras']]
    report={k:dict(joint=int(j),ref=int(n),extras=int(e),emitted=int(p),exact_f1=round(2*j/(n+p),5)) for k,(j,n,e,p) in res.items()};(out/'summary.json').write_text(json.dumps(report,indent=1));print(a.name,max(v['exact_f1'] for v in report.values()),flush=True)
def main(a):
    runner=Runner(a.weights);cfg=json.loads(Path(a.config).read_text());rows=[r for r in json.loads((DATA/'panel.json').read_text()) if r['split']==a.split]
    out=ROOT/'runs'/a.name;out.mkdir(exist_ok=False)
    summaries=defaultdict(list);results={}
    for r in rows:
        d=DATA/'stress'/r['key'];ref=json.loads((d/'ref.json').read_text())
        for cond in ('clean','p6','p12','six-clean','six-p12','sax-offline-clean','sax-offline-p12','sax-short-clean','sax-short-p12','sax-medium-clean','sax-medium-p12','roll6-clean','roll6-p12'):
            wav=d/(cond+'.wav')
            if not wav.exists():continue
            y,sr=sf.read(wav,dtype='f');assert sr==22050
            row={}
            for decoder in (['stage-auto','stage-cue','select'] if cond in ('clean','p6','p12') else ['stage-cue','comb','select']):
                original=cond in ('clean','p6','p12')
                if decoder.startswith('stage'):
                    mode='auto' if decoder.endswith('auto') else 'cue';ev=fast(runner,y,'auto' if mode=='auto' else r['family'],cfg[mode])
                else:ev,_=process_file(wav,decoder,256)
                if not original: # Never imply that a pre-rendered separation was instantaneous.
                    ev=[{k:v for k,v in e.items() if k!='delivered'} for e in ev]
                s=score(ref['notes'],ev,ref['intervals']);row[decoder]=summary([s]);summaries[cond+':'+decoder].append(s)
                (out/(r['key']+'-'+cond+'-'+decoder+'.json')).write_text(json.dumps(dict(events=ev,score=s)))
            results[r['key']+':'+cond]=row
    report=dict(split=a.split,per_clip=results,aggregate={k:summary(v) for k,v in summaries.items()});(out/'summary.json').write_text(json.dumps(report,indent=1));print(a.name,'ready')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--weights',required=True);ap.add_argument('--config');ap.add_argument('--split',choices=['val','held']);ap.add_argument('--tune',action='store_true')
    a=ap.parse_args();tune(a) if a.tune else main(a)
