"""Measured end-to-end rolling sax + chosen pitch backend, not the time to read a pre-rendered stem.
Split 14 s excerpts into real causal source blocks, charge measured separator and pitch calls serially."""
import json,argparse,sys,time
from pathlib import Path
from dataclasses import asdict
import soundfile as sf,numpy as np
from snapshot import DATA,ROOT
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from evaluate import summary
from bs2.score import score
from bs2.engine import Engine
from readyline.runtime import StageEngine,Runner
from readyline.contour import Contour
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',required=True);ap.add_argument('--weights',required=True);ap.add_argument('--config',required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    cfg=json.loads(Path(a.config).read_text())['cue'];runner=Runner(a.weights);rows=[]
    for r in json.loads((DATA/'panel.json').read_text()):
        if r['split']!=a.split:continue
        d=DATA/'stress'/r['key'];ref=json.loads((d/'ref.json').read_text())
        for cut in sorted([*d.glob('sax-*.json'),*d.glob('roll6-*.json')]):
            info=json.loads(cut.read_text())
            if 'timing' not in info:continue
            y,sr=sf.read(cut.with_suffix('.wav'),dtype='f')
            for name in ('stage','comb'):
                if name=='stage':
                    e=StageEngine(sr,r['family'],runner=runner,threshold=cfg.get('threshold',.68))
                    if cfg.get('decoder')=='contour':e.dec=Contour(**cfg['params'])
                else:e=Engine(sr,'comb')
                prior=0;done=0.;em=[]
                for b in info['timing']:
                    n=round(b['output_end']*sr);begin=time.perf_counter();ev=e.feed(y[prior:n]);dt=time.perf_counter()-begin
                    # A single stream worker, including the actual 256-sample input quantum, guaranteed order.
                    arrival=np.ceil(b['arrival']*sr/256)*256/sr;done=max(arrival,done)+b['cost']+dt;prior=n
                    em.extend(dict(asdict(e),delivered=done) for e in ev)
                s=score(ref['notes'],em,ref['intervals']);rows.append(dict(key=r['key'],cut=cut.stem,decoder=name,frames_in=len(y),last_done=done,stage=summary([s]),sep_block_cost_ms_p50=1000*np.median([b['cost'] for b in info['timing']])))
    a.out.write_text(json.dumps(rows,indent=1))
if __name__=='__main__':main()
