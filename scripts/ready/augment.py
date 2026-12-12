import csv,json,sys,hashlib
from snapshot import ROOT,DATA
sys.path.insert(0,str(ROOT))
import numpy as np,soundfile as sf
from readyline.features import file_features
def main():
    rows=[r for r in csv.DictReader((DATA/'manifest.csv').open()) if r['split']=='train' and r['status']=='accepted']
    bank=DATA/'train-kit';donors=json.loads((bank/'donors.json').read_text());sigs={r['vid']:sf.read(bank/(r['key']+'.wav'),dtype='f')[0] for r in donors}
    logs=[]
    for r in rows:
        rng=np.random.default_rng(int(hashlib.sha256(('aug|'+r['key']).encode()).hexdigest()[:8],16));y,sr=sf.read(ROOT/r['audio'],dtype='f');dr=np.zeros_like(y)
        # Random 7.8s takes, 50ms crossfades, matched to tune RMS, not isolated reference symbols.
        i=0;fade=1102;peers=[k for k in sigs if k!=r['vid']]
        while i<len(y):
            k=rng.choice(peers);x=sigs[k];n=min(len(x),len(y)-i);level=rng.uniform(-10,1)
            seg=x[:n].copy()*(np.mean(y[i:i+n]**2)**.5+.003)/(np.mean(x**2)**.5+.0003)*10**(level/20)
            if i>0 and n>fade:seg[:fade]*=np.linspace(0,1,fade)
            if i+n<len(y):seg[-fade:]*=np.linspace(1,0,fade)
            dr[i:i+n]+=seg
            if i+n>=len(y):break
            i+=n-fade
        np.save(DATA/'features'/(r['key']+'.loud.npy'),file_features(y+dr).astype('e'))
        logs.append(dict(key=r['key'],split=r['split'],mixture_to_added_kit_db=round(float(10*np.log10(np.mean(y*y)/max(1e-9,np.mean(dr*dr)))),2)))
    (bank/'augmentation.json').write_text(json.dumps(logs,indent=1))
if __name__=='__main__':main()
