import argparse,csv,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np,soundfile as sf
from snapshot import ROOT,DATA
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from readyline.features import FAMILY,FAMILIES,file_features
from readyline.runtime import Runner,batched,decode_fast
from bs2.score import score
from evaluate import summary
def main():
    ap=argparse.ArgumentParser();ap.add_argument('weights');ap.add_argument('--name',required=True);a=ap.parse_args()
    runner=Runner(a.weights);rows=[r for r in csv.DictReader((DATA/'manifest.csv').open()) if r['split']=='val' and r['status']=='accepted'];d=ROOT/'runs'/a.name;d.mkdir(exist_ok=False)
    agg=defaultdict(lambda:np.zeros(4,dtype=int))
    for r in rows:
        y,sr=sf.read(ROOT/r['audio'],dtype='f');x=file_features(y);ref=json.loads((ROOT/r['reference']).read_text())
        for cue in ('auto',FAMILY[r['instrument']]):
            z=batched(runner,x,FAMILIES.index(cue))
            np.save(d/(r["key"]+"-"+cue+".npy"),z.astype("f2"))
            for th in (.36,.48,.56,.62,.68,.73,.78,.83):
                for tr in (False,True):
                    ev=decode_fast(z,th,tr);s=score(ref['notes'],ev,ref['intervals']);key=f'{"auto" if cue=="auto" else "cue"}:{th}:{tr}'
                    agg[key]+=[s['joint'],s['verified'],s['extras'],s['matched']+s['extras']]
    report={k:dict(joint=int(j),ref=int(n),extras=int(e),emitted=int(p),exact_f1=round(2*j/(n+p),5)) for k,(j,n,e,p) in agg.items()}
    (d/'summary.json').write_text(json.dumps(report,indent=1)+'\n');print(sorted(report.items(),key=lambda kv:-kv[1]['exact_f1'])[:6])
if __name__=='__main__':main()
