"""Independent within-pitch interventions. The horn and piano are not inference inputs."""
from collections import defaultdict,Counter
import argparse
from pathlib import Path
import soundfile as sf
from .panel import ROOT,D,read,write
from .matrix import gather,blocks,release,defaults
from .calibrate import candidates

def swaps(split):
    d=ROOT.parent/'bs4/data/length-v1/controls'/split
    counts=defaultdict(Counter)
    for m in read(d/'index.json'):
        if m['kind'] not in ('stop','continue','overlay','overlap','takeover'):continue
        with sf.SoundFile(d/(m['key']+'.wav')) as f:
            sr=f.samplerate;size=len(f);e=gather(blocks(f),sr,policies=['v1','balanced'])
        for name,(v,raw) in e.items():
            if name=='v1':variants={'v1':defaults()}
            elif split=='development':variants=candidates()
            else:
                from foreground_v1.runtime import release_settings
                variants={'balanced':release_settings()}
            for key,notes in release(v,raw,sr,size,variants).items():
                probe=m['probe']
                picked=[n for n in notes if abs(n[0]/sr-m['test_on'])<=.06 and n[2]==m['pitch']]
                active=[n for n in notes if n[0]/sr<=probe<n[1]/sr]
                kind=m['kind']
                ok=bool(picked and (picked[0] in active if kind in ('continue','overlay') else not active))
                q=counts[key]
                q[kind+'_n']+=1;q[kind+'_init']+=bool(picked);q[kind]+=ok
    write(D/('swap-'+split+'.json'),dict(counts))
    for name,r in counts.items():
        print(name,*[f"{r[k]}/{r[k+'_init']}/{r[k+'_n']}" for k in ('stop','takeover','overlap','continue','overlay')])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['development','comparison']);swaps(p.parse_args().split)
