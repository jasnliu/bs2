"""Run one frozen profile on audio only, then load references and score; cache a take once."""
import argparse,csv,json,sys,hashlib
from datetime import datetime,timezone
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from bs2.io import process_file
from bs2.score import score,approved_readings
def summary(scores):
    d={}
    for k in ('reference','verified','matched','pitched_matches','joint','extras','misses','octaves','rest_extras','repeat_targets','repeat_correct'):
        d[k]=sum(x[k] for x in scores)
    for k in ('timing_ms','decision_ms','latency_ms'):
        x=np.asarray([v for row in scores for v in row[k]])
        if len(x):
            d[k]={'p50':round(float(np.median(x)),2),'p95':round(float(np.percentile(x,95)),2),'max':round(float(x.max()),2),'abs_p50':round(float(np.median(abs(x))),2),'abs_p95':round(float(np.percentile(abs(x),95)),2)}
    return d
def main():
    ap=argparse.ArgumentParser();ap.add_argument('profile');ap.add_argument('--split',choices=('dev','held'),default='dev');ap.add_argument('--name',required=True);ap.add_argument('--paced',action='store_true');ap.add_argument('--manifest',default='data/wjd/manifest.csv')
    a=ap.parse_args();dest=ROOT/'runs'/a.name;dest.mkdir(exist_ok=False,parents=True)
    rows=[r for r in csv.DictReader(open(ROOT/a.manifest)) if r['split']==a.split];sources={};scores={}
    if not rows:raise ValueError('empty evaluation split')
    for r in rows:
        path=r['audio']
        if path not in sources:
            ev,info=process_file(ROOT/path,a.profile,256,a.paced);sources[path]=ev
            (dest/(Path(path).stem+'.events.json')).write_text(json.dumps(dict(info=info,events=ev),indent=1))
        rf=json.loads((ROOT/r['reference']).read_text());ref,readings=approved_readings(rf['notes'],sources[path],rf.get('approved_gestures',[]));scores[r['key']]=s=score(ref,sources[path],rf['intervals']);s['approved_readings']=readings
        (dest/(r['key']+'.score.json')).write_text(json.dumps(s,indent=1))
        print(r['key'],s['joint'],s['verified'],'extra',s['extras'],'miss',s['misses'],flush=True)
    d=summary(scores.values());report={'command':sys.argv,'utc':datetime.now(timezone.utc).isoformat(),'files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*sorted((ROOT/'bs2').glob('*.py')),Path(__file__),ROOT/a.manifest,*sorted((ROOT/'models').glob('*.npz')),*sorted((ROOT/'models').glob('*.onnx'))]},'audio_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},'reference_sha256':{r['reference']:hashlib.sha256((ROOT/r['reference']).read_bytes()).hexdigest() for r in rows},'metric':'one-to-one onset +/-50ms proxy','aggregate':d,'by_take':{k:summary([v]) for k,v in scores.items()}};(dest/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(d,flush=True)
if __name__=='__main__':main()
