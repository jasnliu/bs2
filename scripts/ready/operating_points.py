"""Post-freeze paired hardware-cost measurement. Every preregistered held panel member; same unit of input."""
import json,sys
from collections import defaultdict
from snapshot import ROOT,DATA
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from readyline.transport import process
from bs2.score import score
from evaluate import summary
def main():
    out=ROOT/'runs/ready2-held-budgets';out.mkdir(exist_ok=False);agg=defaultdict(list);rows={}
    for r in json.loads((DATA/'panel.json').read_text()):
        if r['split']!='held':continue
        d=DATA/'stress'/r['key'];ref=json.loads((d/'ref.json').read_text())
        for cond in ('clean','p12'):
            for timing in ('quick','balanced','confirm'):
                e,info=process(d/(cond+'.wav'),r['family'],block=256,timing=timing)
                s=score(ref['notes'],e,ref['intervals']);agg[cond+':'+timing].append(s);rows[':'.join((r['key'],cond,timing))]=dict(info=info,score=summary([s]))
    (out/'summary.json').write_text(json.dumps(dict(aggregate={k:summary(v) for k,v in agg.items()},per_clip=rows),indent=1)+'\n')
if __name__=='__main__':main()
