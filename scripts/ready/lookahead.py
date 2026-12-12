"""A matched test of genuine future samples vs extrapolated right context, plus delayed pitch confirmation."""
import argparse,json,sys,time
from collections import deque,defaultdict
from dataclasses import asdict
import numpy as np,soundfile as sf
from snapshot import ROOT,DATA
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from evaluate import summary
from readyline.runtime import StageEngine,Runner
from readyline.contour import Contour
from bs2.score import score
from readyline.runtime import Confirmation as Later
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--weights',required=True);ap.add_argument('--config',required=True);ap.add_argument('--name',required=True);a=ap.parse_args();d=ROOT/'runs'/a.name;d.mkdir(exist_ok=False)
    cfg=json.load(open(a.config))['cue'];runner=Runner(a.weights);tot=defaultdict(list);by={}
    for r in json.loads((DATA/'panel.json').read_text()):
        if r['split']!='val':continue
        src=DATA/'stress'/r['key'];rf=json.loads((src/'ref.json').read_text());y,sr=sf.read(src/'clean.wav',dtype='f')
        for future,late in [(0,False),(4,False),(8,False),(8,True)]:
            e=StageEngine(sr,r['family'],runner=runner,threshold=cfg.get('threshold',.68),future=future)
            if cfg.get('decoder')=='contour':e.dec=Contour(**cfg['params'])
            if late:e.dec=Later(e.dec)
            ev=[];done=0.;t=0
            for j in range(0,len(y),256):
                b=y[j:j+256];t+=len(b);start=time.perf_counter();ee=e.feed(b);done=max(t/sr,done)+time.perf_counter()-start
                ev.extend(dict(asdict(x),delivered=done) for x in ee)
            s=score(rf['notes'],ev,rf['intervals']);k=f'future{future}'+('-confirm' if late else '');tot[k].append(s);by[r['key']+':'+k]=summary([s])
    out=dict(aggregate={k:summary(v) for k,v in tot.items()},by_solo=by,clock='22.05 kHz/256; mono file replay; measured block compute/backlog');(d/'summary.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
