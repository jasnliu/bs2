"""Boost the drum2 estimate already present in ANY same-clock original; streaming two-pass gain.
This script does not contact the Internet or call the extractor. Refuses the downloader's tree as output."""
import argparse,sys,math
from pathlib import Path
import numpy as np,soundfile as sf
from snapshot import ROOT
def render(original,stem,output,db):
    forbidden=(ROOT.parent/'data').resolve();o=output.resolve()
    if o.is_relative_to(forbidden) or o in (original.resolve(),stem.resolve()) or output.exists() or output.is_symlink():raise ValueError('choose a NEW output outside the shared audio folder')
    if not np.isfinite(db) or not -40<=db<=30:raise ValueError('choose a finite boost from -40 to +30 dB')
    factor=10**(db/20)-1
    with sf.SoundFile(original) as a,sf.SoundFile(stem) as b:
        if a.samplerate!=b.samplerate or len(a)!=len(b):raise ValueError('sample rates and frame counts must match exactly')
        def blocks():
            a.seek(0);b.seek(0)
            for x in a.blocks(32768,dtype='float32',always_2d=True):
                d=b.read(len(x),dtype='float32',always_2d=True);y=x.mean(1)+factor*d.mean(1)
                if not np.isfinite(y).all():raise ValueError('non-finite source')
                yield y
        gain=min(1.,.98/max(1e-9,max(np.max(abs(y)) for y in blocks())))
        output.parent.mkdir(exist_ok=True,parents=True)
        with sf.SoundFile(output,'x',a.samplerate,1,format='WAV',subtype='FLOAT') as f:
            for y in blocks():f.write(gain*y)
    return gain
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('original',type=Path);ap.add_argument('stem',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--db',type=float,default=6);a=ap.parse_args();print('global headroom multiplier:',render(a.original,a.stem,a.output,a.db))
