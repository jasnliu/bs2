"""Research-only bounded rhythm-section subtraction. One network; never use a generated boost stem.
Decode on short true windows, explicitly disabling Demucs's training-length padding. No transformer history between windows.
Compare short inference to the stock padded call (cost), then evaluate accuracy, not just speed."""
import argparse,json,time
from pathlib import Path
import numpy as np,soundfile as sf,torch
from snapshot import ROOT,DATA,sha
from hostguard import heavy
from rhythm6 import M,DIGEST
from demucs.hf import load_safetensors_model
def forward(m,mono):
    x=torch.from_numpy(mono);sg=x.std()+1e-8;mu=x.mean()
    with torch.inference_mode():s=m(((x-mu)/sg)[None,None].expand(1,2,-1).contiguous())[0].mean(1)*sg+mu
    return mono-s[[m.sources.index(v) for v in ['drums','piano','bass']]].sum(0).numpy()
def render(m,y,left,hop,right):
    x=np.empty(2*len(y),'f');x[::2]=y;x[1::2]=(y+np.r_[y[0],y[:-1]])*.5;padded=np.r_[np.zeros(left,'f'),x];out=[];clocks=[];done=0.;idx=0
    while idx+hop+right<=len(x):
        latest=(idx+hop+right)/44100;t=time.perf_counter();v=forward(m,padded[idx:idx+left+hop+right]);out.append(v[left:left+hop:2].copy());cost=time.perf_counter()-t;done=max(latest,done)+cost
        clocks.append(dict(arrival=latest,done=done,cost=cost,output_end=(idx+hop)/44100));idx+=hop
    return np.concatenate(out),dict(rate=44100,left=left,hop=hop,right=right,timing=clocks,clock='bounded research model; stock training-length padding disabled',model=DIGEST)
def main():
    a=argparse.ArgumentParser();a.add_argument('--split',required=True);a.add_argument('--per-family',type=int,default=1);a.add_argument('--conditions',nargs='+',default=['clean','p12']);a.add_argument('--tag',default='roll6');a.add_argument('--threads',type=int,default=3);a.add_argument('--families',nargs='*');a.add_argument('--probe',action='store_true');args=a.parse_args();guard=heavy()
    assert sha(M)==DIGEST;torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    m=load_safetensors_model(M).eval();left,hop,right=16384,8192,4096;rng=np.random.default_rng(14);sample=rng.normal(0,.03,left+hop+right).astype('f')
    if args.probe:
        t=time.perf_counter();forward(m,sample);stock=time.perf_counter()-t
    m.use_train_segment=False;forward(m,sample)
    if args.probe:
        dt=[]
        for _ in range(4):
            t=time.perf_counter();forward(m,sample);dt.append(time.perf_counter()-t)
        (DATA/'roll6-probe.json').write_text(json.dumps(dict(stock_padded_call_s=stock,short_s=dt,hop_s=hop/44100,window_s=len(sample)/44100,right_s=right/44100,threads=args.threads),indent=1))
    cnt={}
    for r in json.loads((DATA/'panel.json').read_text()):
        if r['split']!=args.split or args.families and r['family'] not in args.families:continue
        family=r['family'];cnt[family]=cnt.get(family,0)+1
        if cnt[family]>args.per_family:continue
        d=DATA/'stress'/r['key']
        for cond in args.conditions:
            base=d/(args.tag+'-'+cond)
            if base.with_suffix('.json').exists():continue
            y,sr=sf.read(d/(cond+'.wav'),dtype='f');assert sr==22050
            out,info=render(m,y,left,hop,right);assert np.isfinite(out).all()
            sf.write(base.with_suffix('.wav'),out,sr,subtype='FLOAT');base.with_suffix('.json').write_text(json.dumps(info))
            print(r['key'],cond,info['timing'][-1]['done'],flush=True)
if __name__=='__main__':main()
