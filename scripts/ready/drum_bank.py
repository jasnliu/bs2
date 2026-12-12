"""A training-only kit bank. Each drum donor comes from a ready WJD training take; never use an evaluation donor."""
import csv,json,sys,hashlib,math
from pathlib import Path
from snapshot import ROOT,DATA,stat,sha
import numpy as np,soundfile as sf,torch,soxr
D=ROOT.parent/'drum2';sys.path.insert(0,str(D));from separate_demucs import load_model,DIGEST
def main():
    from hostguard import heavy
    guard=heavy()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);m=load_model().eval();bank=DATA/'train-kit';bank.mkdir(exist_ok=True)
    rows=sorted([r for r in csv.DictReader((DATA/'manifest.csv').open()) if r['split']=='train' and r['status']=='accepted'],key=lambda r:hashlib.sha256(('kit-bank|'+r['vid']).encode()).digest());files={f['vid']:f for f in json.loads((DATA/'snapshot.json').read_text())['files']};seen=set();meta=[]
    for r in rows:
        if r['performer'] in seen:continue
        file=files[r['vid']];sr=file['sr'];assert file['stat']==stat(Path(file['path']))
        start=round(.5*(int(r['source_start_frame'])+int(r['source_end_frame']))-3.9*sr)
        with sf.SoundFile(file['path']) as f:
            f.seek(start);mix=f.read(round(7.8*sr),dtype='f',always_2d=True)
        if mix.shape[1]==1:mix=np.repeat(mix,2,axis=1)
        inp=soxr.resample(mix,sr,44100,quality='VHQ')[:343980].T.copy()
        if inp.shape[-1]!=343980:continue
        t=torch.from_numpy(inp);mu,sc=t.mean(0).mean(),t.mean(0).std()+1e-8
        with torch.inference_mode():v=(m(((t-mu)/sc)[None])[0,0].mean(0)*sc+mu).numpy()
        out=soxr.resample(v,44100,22050,quality='VHQ');rms=float(np.mean(out**2)**.5)
        if rms<.001:continue
        path=bank/(r['key']+'.wav');sf.write(path,out,22050,subtype='FLOAT');seen.add(r['performer']);meta.append(dict(key=r['key'],vid=r['vid'],source_frame=start,rms=rms,hash=sha(path),model=DIGEST));print(r['key'],rms,flush=True)
        if len(meta)==8:break
    (bank/'donors.json').write_text(json.dumps(meta,indent=1)+'\n')
if __name__=='__main__':main()
