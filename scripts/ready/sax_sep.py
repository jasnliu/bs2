"""Evaluate the FiloSax model on YOUR mono mixture, not reference-derived stems.
Standard long context = offline diagnostic. Rolling = bounded arrival; retains a block only once."""
import argparse,json,sys,time,hashlib
from pathlib import Path
from snapshot import ROOT,DATA,sha
import numpy as np,soundfile as sf,torch
from demucs.hdemucs import HDemucs
from demucs.states import load_model
P=ROOT/'models/optional/filosax-4a801bc0.th';SHA='4a801bc00f0e21d476edef1d9fa25dbcb088e3bae0a4092e590167ae26dbe360'
def load():
    if sha(P)!=SHA:raise ValueError('unverified weights')
    with torch.serialization.safe_globals([HDemucs]):
        pkg=torch.load(P,weights_only=True,map_location='cpu')
    if pkg['klass'] is not HDemucs or pkg['kwargs']['sources']!=['Sax','BackingMono']:raise ValueError('unexpected model')
    return load_model(pkg,strict=True).eval()
def forward(m,x):
    a=torch.from_numpy(x).float();mu=a.mean();s=a.std()+1e-7
    with torch.inference_mode():z=m(((a-mu)/s)[None,None].expand(-1,2,-1).contiguous())[0,0].mean(0)
    return (z*s+mu).numpy()
def sep(m,y,mode):
    # Input is always 22.05 kHz. Causal 2x interpolation uses last and current only; output aligns
    # to the file grid (0.5 sample interpolation bias, <0.03 ms); matched clean and loud paths.
    x=np.empty(2*len(y),'f');x[::2]=y;x[1::2]=(y+np.r_[y[0],y[:-1]])*.5
    if mode=='offline':
        t=time.perf_counter();out=forward(m,x)[::2].copy();return out,dict(seconds=time.perf_counter()-t,clock='full input available; offline only; no stage delay')
    left,hop,right={'short':(8192,4096,2048),'medium':(16384,8192,4096),'long':(32768,12288,8192)}[mode]
    padded=np.concatenate((np.zeros(left,'f'),x));out=[];timing=[];target=0;backend=0
    while target+hop+right<=len(x):
        latest=(target+hop+right)/44100
        t=time.perf_counter();raw=forward(m,padded[target:target+left+hop+right])
        out.append(raw[left:left+hop:2].copy());cost=time.perf_counter()-t
        backend=max(latest,backend)+cost;timing.append(dict(arrival=latest,done=backend,cost=cost,output_end=(target+hop)/44100));target+=hop
    return np.concatenate(out),dict(clock='new output on each hop after real right context; measured CPU and serial backlog',left=left,hop=hop,right=right,rate=44100,timing=timing)
def main():
    from hostguard import heavy
    guard=heavy()
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['val','held'],required=True);ap.add_argument('--modes',nargs='+',default=['short','medium','offline']);ap.add_argument('--conditions',nargs='+',default=['clean','p12']);ap.add_argument('--count',type=int,default=99);ap.add_argument('--threads',type=int,default=2);a=ap.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);m=load();forward(m,np.zeros(16384,'f'))
    rows=[r for r in json.loads((DATA/'panel.json').read_text()) if r['split']==a.split and r['family']=='sax'][:a.count]
    for r in rows:
        d=DATA/'stress'/r['key']
        for cond in a.conditions:
            y,sr=sf.read(d/(cond+'.wav'),dtype='f');assert sr==22050
            for mode in a.modes:
                dst=d/f'sax-{mode}-{cond}'
                if dst.with_suffix('.json').exists():continue
                out,info=sep(m,y,mode);assert np.isfinite(out).all()
                sf.write(dst.with_suffix('.wav'),out,22050,subtype='FLOAT');dst.with_suffix('.json').write_text(json.dumps(info));print(r['key'],cond,mode,info.get('seconds') or (len(out)/sr,info['timing'][-1]['done']),flush=True)
if __name__=='__main__':main()
