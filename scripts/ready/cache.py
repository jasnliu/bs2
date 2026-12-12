"""Training data caches never cross the recording-group split. No test reads for optimization."""
import sys,csv,json
from pathlib import Path
import numpy as np,soundfile as sf
from concurrent.futures import ProcessPoolExecutor
from snapshot import ROOT,DATA
sys.path.insert(0,str(ROOT))
from readyline.features import file_features,clock,P,RATE,HOP,W
def cache(r):
    dest=DATA/'features'/r['key'];y,sr=sf.read(ROOT/r['audio'],dtype='f');assert sr==RATE
    x=file_features(y);np.save(str(dest)+'.x.npy',x.astype('e'))
    t=clock(np.arange(len(x)));active=np.full(len(x),-1,'i2');on=np.full(len(x),-1,'i2');weight=np.zeros(len(x),'f')
    ref=json.loads((ROOT/r['reference']).read_text())
    for n in ref['notes']:
        if n['p'] is None or not P[0]<=n['p']<=P[-1]:continue
        p=n['p']-P[0];j=np.searchsorted(t,n['t'])
        active[j:np.searchsorted(t,n['t']+n['dur'])]=p
        # Onset targets are pitch-specific Gaussian ridges; the rest of the image is negative.
        jj=int(round((n['t']*RATE+W/2)/HOP-1));i=np.arange(max(0,jj-2),min(len(t),jj+3))
        v=np.exp(-.5*((t[i]-n['t'])/.012)**2)
        better=v>weight[i];on[i[better]]=p;weight[i[better]]=v[better]
    lo,hi=ref['intervals'][0];mask=(t>=lo)&(t<hi);np.savez(str(dest)+'.y.npz',active=active,on=on,weight=weight.astype('f2'),mask=mask)
    return len(x)
if __name__=='__main__':
    (DATA/'features').mkdir(exist_ok=True);rows=[r for r in csv.DictReader((DATA/'manifest.csv').open()) if r['split']=='train' and r['status']=='accepted']
    with ProcessPoolExecutor(2) as ex:print(len(rows),sum(ex.map(cache,rows)),'training frames',flush=True)
