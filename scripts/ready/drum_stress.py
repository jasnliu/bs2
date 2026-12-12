"""Offline stress generator only. Use drum2's unmodified checked drum-FT network on ORIGINAL stereo."""
import sys,os,json,hashlib,math,time
from pathlib import Path
from snapshot import ROOT,DATA,stat
D=ROOT.parent/'drum2';sys.path.insert(0,str(D))
import numpy as np,soundfile as sf,torch,soxr
from separate_demucs import load_model,DIGEST
from demucs.apply import apply_model
from datetime import datetime,timezone
def avail():
    return int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable:')).split()[1])//1024
def main():
    torch.set_num_threads(3);torch.set_num_interop_threads(1);torch.manual_seed(18)
    panel=json.loads((DATA/'panel.json').read_text());snap=json.loads((DATA/'snapshot.json').read_text());sources={f['vid']:f for f in snap['files']};sd=DATA/'stress';sd.mkdir(exist_ok=True)
    model=load_model().eval();ratio={f'p{n}':10**(n/20)-1 for n in (6,12)}
    for r in panel:
        dst=sd/r['key'];dst.mkdir(exist_ok=True)
        if (dst/'info.json').exists():continue
        if avail()<1800:raise RuntimeError('insufficient available memory; resume later')
        file=sources[r['vid']];sr=file['sr'];i=int(r['source_start_frame'])+round(r['cut']*sr);end=i+14*sr
        assert stat(Path(file['path']))==file['stat']
        with sf.SoundFile(file['path']) as f:
            f.seek(i);mix=f.read(end-i,dtype='float32',always_2d=True)
        assert len(mix)==14*sr
        if mix.shape[1]==1:mix=np.repeat(mix,2,axis=1)
        x=torch.from_numpy(soxr.resample(mix,sr,44100,quality='VHQ').T.copy());mu=x.mean(0).mean();sg=x.mean(0).std()+1e-8
        t=time.perf_counter()
        with torch.inference_mode():
            pred=apply_model(model,((x-mu)/sg)[None],device='cpu',shifts=0,overlap=.25,progress=False)[0,0]*sg+mu
        ds=soxr.resample(pred.mean(0).numpy(),44100,22050,quality='VHQ');raw=soxr.resample(mix.mean(1),sr,22050,quality='VHQ');assert len(ds)==len(raw)
        cond=dict(clean=raw,**{k:raw+v*ds for k,v in ratio.items()});gain=min(1.,.92/max(np.abs(v).max() for v in cond.values()))
        for k,v in cond.items():sf.write(dst/(k+'.wav'),v*gain,22050,subtype='FLOAT')
        sf.write(dst/'estimated-drums.wav',ds*gain,22050,subtype='FLOAT')
        ref=json.loads((ROOT/r['reference']).read_text());shift=i/sr-ref['source_zero'];notes=[dict(n,t=n['t']-shift) for n in ref['notes'] if 0<=n['t']-shift<14]
        (dst/'ref.json').write_text(json.dumps(dict(notes=notes,intervals=[[r['lo'],r['hi']]],source_zero=i/sr)))
        info=dict(key=r['key'],source_start_frame=i,sr=sr,amp_gain=float(gain),stem_rms=float(np.mean(ds**2)**.5),mixture_rms=float(np.mean(raw**2)**.5),model_sha256=DIGEST,model='HTDemucs-FT f7e0c4bc drum member; shifts=0, overlap=.25, CPU',conditions_db=[0,6,12],wall_seconds=time.perf_counter()-t,output_frames=len(raw))
        (dst/'info.json').write_text(json.dumps(info,indent=1));print(r['key'],r['split'],round(info['wall_seconds'],2),flush=True)
if __name__=='__main__':main()
