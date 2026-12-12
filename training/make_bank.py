"""Training only. Build a deterministic short-note bank, without opening audio hardware."""
from pathlib import Path
import sys,csv,tarfile,io
import numpy as np
from scipy import signal
import soundfile as sf
import fluidsynth

ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'data/train'; SR=22050
# Group labels describe generated foreground, not a live roster. Piano, comping guitar,
# bass etc also occur as accompaniment; do not equate instrument identity with target.
PGS=[0,1,4,5,11,16,24,25,26,27,28,32,33,34,35,40,41,56,57,59,60,64,65,66,67,68,69,70,71,73]
def trim(x):
    x=x-x[:max(1,min(100,len(x)))].mean() if len(x)>100 else x
    pk=max(.00002,np.max(abs(x))); loud=np.flatnonzero(abs(x)>.07*pk)
    if len(loud):x=x[max(0,int(loud[0])-65):]
    return (x/(np.sqrt(np.mean(x[:min(len(x),8000)]**2))+.0002)).astype('f')
def main(tiny=False):
    D.joinpath('derived').mkdir(exist_ok=True);keys=[];samples=[];dur=SR*3//4
    def add(key,sound):
        sound=trim(sound);sample=np.zeros(dur,'f')
        n=min(dur,len(sound));sample[:n]=sound[:n];samples.append(np.float16(sample));keys.append(key)
    if tiny:
        meta={r['Path']:r for r in csv.DictReader(open(D/'raw/TinySOL_metadata.csv'))}
        codes={k:i+200 for i,k in enumerate(['TpC','TTbn','Hn','ASax','ClBb','Fl','Bn','Ob','Vn','Va','Vc','Cb','BTb'])}
        with tarfile.open(D/'raw/TinySOL.tar.gz','r|gz') as ar:
            for m in ar:
                key=m.name.removeprefix('./')
                if not m.isfile() or key not in meta:continue
                r=meta[key];g=r['Instrument (abbr.)'];p=int(r['Pitch ID'])
                if g not in codes or not 27<=p<=100 or r['Dynamics'] not in ('mf','ff','pp'):continue
                x,rate=sf.read(io.BytesIO(ar.extractfile(m).read()),dtype='float32');x=x.reshape(len(x),-1).mean(1)
                if rate!=SR:x=signal.resample_poly(x,SR//np.gcd(SR,rate),rate//np.gcd(SR,rate))
                add((codes[g],p),x)
        mode='real'
    else:
        fs=fluidsynth.Synth(gain=.8,samplerate=SR);sfid=fs.sfload('/usr/share/sounds/sf2/TimGM6mb.sf2')
        fs.set_reverb_level(0.);fs.set_chorus_level(0.)
        for pg in PGS+[128]:
            ch=9 if pg==128 else 0;fs.program_select(ch,sfid,128 if pg==128 else 0,0 if pg==128 else pg)
            for p in (range(35,60) if pg==128 else range(27,101)):
                for vel in [66,102]:
                    fs.all_sounds_off(ch);fs.noteon(ch,p,vel);x=fs.get_samples(dur+2048).astype('f').reshape(-1,2).mean(1)/32768
                    add((pg,p),x)
        fs.delete();mode='gm'
    np.save(D/f'derived/{mode}_samples.npy',np.array(samples));np.save(D/f'derived/{mode}_keys.npy',np.array(keys))
    print(mode,len(keys),'samples',sorted(set(g for g,p in keys)),flush=True)
if __name__=='__main__':main('--tiny' in sys.argv)
