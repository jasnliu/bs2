"""Supplement after freeze: real continuous role changes, NEVER provide the handoff time or role to the detector."""
import csv,json,sys,math
from collections import defaultdict,Counter
from dataclasses import asdict
import numpy as np,soundfile as sf
from snapshot import ROOT,DATA,stat
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from bs2.engine import Engine
from bs2.score import score
from readyline.transport import Performance
def main():
    rows=list(csv.DictReader((DATA/'manifest.csv').open()));files={r['vid']:r for r in json.loads((DATA/'snapshot.json').read_text())['files']};groups=defaultdict(list);d=ROOT/'runs/ready2-handoffs';d.mkdir(exist_ok=False)
    for r in rows:
        if r['split']!='held':continue
        ref=json.loads((ROOT/r['reference']).read_text());z=ref['source_zero'];notes=[dict(n,t=n['t']+z) for n in ref['notes']]
        groups[r['vid']].append((notes[0]['t'],notes[-1]['t']+notes[-1]['dur'],r,notes))
    out=[]
    for vid,solos in groups.items():
        solos.sort(key=lambda q:q[0])
        for a,b in zip(solos,solos[1:]):
            gap=b[0]-a[1]
            if a[2]['performer']==b[2]['performer'] or not 0<=gap<=4:continue # no overlapping soloist boundary
            f=files[vid];sr=f['sr'];assert f['stat']==stat(__import__('pathlib').Path(f['path']));i=max(0,math.floor((b[0]-8)*sr));zero=i/sr
            with sf.SoundFile(f['path']) as src:
                src.seek(i);y=src.read(round(16*sr),dtype='f',always_2d=True).mean(1)
            ref=[dict(n,t=n['t']-zero) for n in b[3] if n['t']<b[0]+5];lo=b[0]-zero;rowscore={}
            for k,engine in [('stage-auto',Performance(sr,'auto')),('select',Engine(sr,'select'))]:
                em=[asdict(x) for j in range(0,len(y),256) for x in engine.feed(y[j:j+256])]
                s=score(ref,em,[[lo-.05,lo+5]]);first=next(x for x in s['details'] if x['kind']!='extra')
                extra=sum(x['kind']=='extra' and abs(x['t']-lo)<=.05 for x in s['details'])
                rowscore[k]=dict(first=first['kind'],extra_near_first=extra,correct_first5s=s['joint'],ref_first5s=s['verified'],extras_first5s=s['extras'],emissions_in_unannotated_gap=sum(a[1]-zero+.05<x['t']<lo-.05 for x in em))
            out.append(dict(vid=vid,from_key=a[2]['key'],to_key=b[2]['key'],from_player=a[2]['performer'],to_player=b[2]['performer'],gap=gap,first_full_source_s=b[0],result=rowscore))
    (d/'summary.json').write_text(json.dumps(out,indent=1)+'\n');print(len(out),{k:dict(Counter(r['result'][k]['first'] for r in out)) for k in ('stage-auto','select')})
if __name__=='__main__':main()
