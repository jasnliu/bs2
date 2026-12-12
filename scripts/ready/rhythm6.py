"""Rhythm removal fallback. Estimate all six stems in ONE network pass on MONO input.
Subtract estimated drums, bass and piano; do not use the drum2 stem that constructed the stress mix."""
import argparse,json,time,sys
from pathlib import Path
from snapshot import ROOT,DATA,sha
import numpy as np,soundfile as sf,torch,soxr
from demucs.hf import load_safetensors_model
from demucs.apply import apply_model
M=ROOT/'models/optional/5c90dfd2.safetensors';DIGEST='d2a1745f0744721f6b8ca5bf469b67c651ea5ed1b52998cab033b2158609d411'
def main():
    from hostguard import heavy
    guard=heavy()
    a=argparse.ArgumentParser();a.add_argument('--split',choices=['held','val'],required=True);a.add_argument('--threads',type=int,default=3);args=a.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.manual_seed(42);assert sha(M)==DIGEST
    m=load_safetensors_model(M).eval()
    rows=[r for r in json.loads((DATA/'panel.json').read_text()) if r['split']==args.split]
    counts={};rs=[]
    for r in rows:
        fam=r['family'];counts[fam]=counts.get(fam,0)+1
        if counts[fam]<=(2 if fam=='sax' else 1):rs.append(r)
    for r in rs:
        d=DATA/'stress'/r['key']
        for cond in ('clean','p12'):
            base=d/('six-'+cond)
            if base.with_suffix('.json').exists():continue
            y,sr=sf.read(d/(cond+'.wav'),dtype='float32');x=soxr.resample(y,sr,44100,quality='VHQ');ten=torch.from_numpy(x);mu,sg=ten.mean(),ten.std()+1e-8;z=((ten-mu)/sg)[None,None].expand(1,2,-1).contiguous()
            start=time.perf_counter()
            with torch.inference_mode():stems=apply_model(m,z,device='cpu',shifts=0,overlap=.25,progress=False)[0].mean(1)*sg+mu
            secs=time.perf_counter()-start
            # Bass/piano are only subtracted for the horn or single-note guitar target.
            pred=x-sum(stems[m.sources.index(s)].numpy() for s in ('drums','piano','bass'))
            out=soxr.resample(pred,44100,sr,quality='VHQ')
            assert len(y)==len(out) and np.isfinite(out).all()
            sf.write(base.with_suffix('.wav'),out,sr,subtype='FLOAT')
            info=dict(model=DIGEST,sources=m.sources,model_segment_s=float(m.segment),train_segment=m.use_train_segment,seconds=secs,clock='offline full-context only',cpu_threads=args.threads)
            base.with_suffix('.json').write_text(json.dumps(info));print(r['key'],cond,round(secs,3),flush=True)
if __name__=='__main__':main()
