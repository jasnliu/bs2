"""Local, private, human-review sampler; no original is distributed and no labels are overwritten."""
import csv,json,sys,html,os
from pathlib import Path
from snapshot import ROOT,DATA
from collections import defaultdict
sys.path.insert(0,str(ROOT))
from bs2.score import score
from readyline.features import FAMILY
def main():
    dst=ROOT/'runs/ready2-review';dst.mkdir(exist_ok=True)
    state=json.loads((ROOT/'runs/ready2-held-stage/summary.json').read_text());rows=[r for r in csv.DictReader((DATA/'manifest.csv').open()) if r['split']=='held']
    body=['<meta charset="utf-8"><title>bs2 local error review</title><style>body{max-width:900px;margin:3rem auto;font:16px system-ui}h1,h2{color:#143956}section{margin-bottom:1.5rem}audio{width:min(450px,90%)}code{background:#eee}</style><h1>Local listening sheet</h1><p>Original mono crops from the ready folder. Audio starts around the cited event. These examples are automatically flagged, not human verdicts. A pitch disagreement may be an ambiguous ornament or a real detector error. They do not change the frozen scores.</p>']
    count=0
    for fam in ('sax','trumpet','trombone','clarinet','guitar'):
        body.append('<h2>'+fam+'</h2>');cand=[r for r in rows if FAMILY[r['instrument']]==fam]
        cand.sort(key=lambda v:state['by_solo'][v['key']]['cue']['joint']/int(v['notes']))
        picks=[cand[0],cand[len(cand)//2],cand[-1]]
        for r in {v['key']:v for v in picks}.values():
            key=r['key'];rf=json.loads((ROOT/r['reference']).read_text());ev=json.loads((ROOT/'runs/ready2-held-stage'/(key+'.events.json')).read_text())['cue']
            result=score(rf['notes'],ev,rf['intervals']);kinds=set()
            for e in result['details']:
                kind=e['kind']
                if kind=='ok' or kind in kinds:continue
                kinds.add(kind);t=e['t'];lo=max(0,t-.9);hi=t+1.35;url=html.escape(os.path.relpath(ROOT/r['audio'],dst))
                about=f"{r['performer']} — {r['title']} ({key}); {kind} at {t:.3f} s in crop / {t+rf['source_zero']:.3f} s in original"
                detail=f"reference {e['p']}" if kind!='extra' else f"extra estimated {e['p']}"
                if 'prediction' in e:detail+=f", estimated {e['prediction']['p']}"
                body.append(f'<section><strong>{html.escape(about)}</strong><br>{detail}<br><audio controls preload="none" src="{url}#t={lo:.3f},{hi:.3f}"></audio></section>');count+=1
    (dst/'index.html').write_text('\n'.join(body));print('review clips',count)
if __name__=='__main__':main()
