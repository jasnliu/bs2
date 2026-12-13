"""Batched bounded-context observations (training/development only)."""
import argparse, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from foreground_v1.features import Reader
from phrasing_v1.observe import Observer
from .panel import D, PRE, STEMS, songs, read

def overlay(x, k):
    # Independently recorded accompaniment from the training partition only.
    choices = []
    for r in read(STEMS/'catalog.json'):
        if r['split'] != 'train': continue
        for inst, spans in r['sections'].items():
            if inst in ('saxophone_alto','saxophone_tenor','trumpet','trombone'):
                for a,b in spans:
                    if b-a>15: choices.append((r['stems']['piano_left'],a,b))
    rng = np.random.default_rng(816+k)
    path,a,b=choices[rng.integers(len(choices))]
    piano = np.load(STEMS/path, mmap_mode='r')[round(a*16000):round(b*16000)].astype('f')/32768
    piano = resample_poly(piano,441,320)
    piano = np.resize(np.roll(piano,rng.integers(len(piano))),len(x))
    rms = lambda y: np.sqrt(np.mean(y*y))
    return x + piano * (rng.uniform(.23,.77)*rms(x)/max(rms(piano),.00001))

def extract(arg):
    key, path, variant = arg
    out=D/'cache'/f'{key}-{variant}.npy'
    if out.exists():return
    with sf.SoundFile(path) as f:
        sr=f.samplerate
        hop=round(sr*.01)
        ob=Observer(sr); reader=Reader(ob)
        pieces=[]
        if variant=='piano':
            mixed=overlay(f.read(dtype='float32'),int(key[1:]))
            blocks=(mixed[j:j+hop*160] for j in range(0,len(mixed),hop*160))
        else:
            blocks=(v.mean(1) for v in f.blocks(blocksize=hop*160,dtype='float32',always_2d=True))
        for x in blocks:
            z=reader.rows(ob.feed(x[:len(x)//hop*hop]))
            if z is not None:pieces.append(z)
    z=np.concatenate(pieces)
    assert np.isfinite(z).all()
    with out.with_suffix('.tmp').open('wb') as f:np.save(f,z)
    out.with_suffix('.tmp').replace(out)
    return len(z)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('sets',nargs='+',choices=('val','train','piano'))
    p.add_argument('-j',type=int,default=4)
    a=p.parse_args()
    for s in a.sets:
        if s=='val':jobs=[(u['id'],u['path'],'val') for u in songs('val')]
        else:jobs=[(r['key'],PRE/'derived'/(r['key']+'.wav'),s) for u in songs('train') for r in u['solos']]
        start=time.time()
        with ProcessPoolExecutor(a.j) as pool:
            n=0
            for i,count in enumerate(pool.map(extract,jobs)):
                n+=count or 0
                if i%20==0 or i+1==len(jobs):print(s,i+1,n,round(time.time()-start,1),flush=True)
if __name__=='__main__':main()
