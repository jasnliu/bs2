"""Single post-freeze evaluation. Fast batched inference equals committed streaming events;
never label its compute time as stage delivery. Frozen baseline events were recorded separately."""
import argparse,csv,json,sys,hashlib
from collections import defaultdict
from snapshot import ROOT,DATA,sha
from pathlib import Path
import numpy as np,soundfile as sf
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from bs2.score import score
from evaluate import summary
from readyline.features import FAMILY,FAMILIES,file_features
from readyline.runtime import Runner,batched,decode_fast,confirmed_logits
from contour_val import events as contour_events
from readyline.features import RATE,HOP
def infer(z,cfg):
    if cfg.get('decoder')=='contour':
        return [dict(t=t,p=p,ready=((i//4+1)*4+8)*HOP/RATE) for t,p,i in contour_events(z,**cfg['params'])]
    return decode_fast(z,cfg['threshold'],cfg.get('transition',False))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=('held','val'),required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--baseline',action='store_true');a=ap.parse_args();a.out.mkdir(exist_ok=False)
    manifest=list(csv.DictReader((DATA/'manifest.csv').open()));path=ROOT/'models/readyline-v2.onnx';cfgpath=ROOT/'models/readyline-v2.json'
    if not a.baseline:runner=Runner(path);cfg=json.loads(cfgpath.read_text())
    train={r['performer'] for r in manifest if r['split']=='train'};dv={r['performer'] for r in manifest if r['split']=='val'}
    rows=[r for r in manifest if r['split']==a.split];agg=defaultdict(list);per={};startup=defaultdict(lambda:[0,0,0]);macro=defaultdict(list)
    for j,r in enumerate(rows):
        key=r['key'];ref=json.loads((ROOT/r['reference']).read_text());family=FAMILY[r['instrument']];modes={}
        if a.baseline:modes['select']=json.loads((ROOT/'runs/ready2-frozen-select'/(key+'.json')).read_text())['events']
        else:
            y,sr=sf.read(ROOT/r['audio'],dtype='float32');x=file_features(y)
            for mode,role in [('auto','auto'),('cue',family)]:
                z=batched(runner,x,FAMILIES.index(role));modes[mode]=infer(z,cfg[mode])
                if mode=='cue':
                    more=infer(confirmed_logits(z),cfg[mode])
                    for e in more:e['ready']+=8*HOP/RATE
                    modes['cue-confirm']=more
            (a.out/(key+'.events.json')).write_text(json.dumps(modes))
        per[key]={}
        for mode,ev in modes.items():
            s=score(ref['notes'],ev,ref['intervals']);first=next((item['kind'] for item in s['details'] if item['kind']!='extra'),None)
            startup[mode][0]+=first=='ok';startup[mode][1]+=first=='pitch';startup[mode][2]+=first=='miss'
            row=per[key][mode]=summary([s]);row['first']=first
            for group in ('all',family,('non-horn' if family=='guitar' else 'horn'),('not-in-train' if r['performer'] not in train else 'in-train'),('unseen-train-or-val' if r['performer'] not in train|dv else 'other')):
                agg[(mode,group)].append({k:v for k,v in s.items() if k!='details'})
            macro[mode].append(row['joint']/row['verified'] if row['verified'] else np.nan)
        if j%15==0:print(j,key,flush=True)
    out=dict(by_solo=per,groups={k+':'+g:summary(v) for (k,g),v in agg.items()},macro_joint={k:float(np.nanmean(v)) for k,v in macro.items()},entrances_correct_wrong_missed=startup,manifest_sha=sha(DATA/'manifest.csv'),n_solos=len(rows),n_videos=len({r['vid'] for r in rows}),n_players=len({r['performer'] for r in rows}),clock='performed times and causal decision horizon; no physical delivery measurement here')
    if not a.baseline:out.update(weights=sha(path),decoder=sha(cfgpath))
    (a.out/'summary.json').write_text(json.dumps(out,indent=1)+'\n');print({k:v['joint'] for k,v in out['groups'].items() if k.endswith(':all')})
if __name__=='__main__':main()
