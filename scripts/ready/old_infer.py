"""Run immutable baseline on unlabeled audio; no reference notes read here."""
import csv,json,sys,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from snapshot import ROOT,DATA
sys.path.insert(0,str(ROOT))
from bs2.io import process_file
def go(r):
    dest=ROOT/'runs/ready2-frozen-select'/r['key'];f=dest.with_suffix('.json')
    if not f.exists():
        e,i=process_file(ROOT/r['audio'],'select',256);tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(dict(events=e,info=i)));tmp.replace(f)
    return r['key']
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=2);a=ap.parse_args();(ROOT/'runs/ready2-frozen-select').mkdir(exist_ok=True)
    rows=[r for r in csv.DictReader((DATA/'manifest.csv').open()) if r['split'] in ('val','held')]
    with ProcessPoolExecutor(a.workers) as ex:
        for i,k in enumerate(ex.map(go,rows)):
            if i%10==0:print(i,k,flush=True)
