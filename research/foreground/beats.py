"""Independent pulse sanity checks; never route beats, clicks or labels to the model."""
import sys
from .panel import ROOT, D, connect, songs,write
sys.path.insert(0,str(ROOT.parent/'bpm2'))
from metronome import detect_beats
import numpy as np
import soundfile as sf

def run():
    c=connect()
    result=[];seen=set()
    for song in songs('later'):
        for s in song['solos']:
            if s['instrument'] in seen:continue
            seen.add(s['instrument'])
            with sf.SoundFile(song['path']) as f:
                sr=f.samplerate;i=max(0,round((s['first']-1)*sr));f.seek(i)
                y=f.read(min(round(50*sr),round(s['end']*sr)-i),dtype='float32',always_2d=True)
            b=detect_beats(y,sr)+i/sr
            r=np.array([v[0]*s['scale']+s['shift'] for v in c.execute(
               'select onset from beats where melid=? order by onset',(s['melid'],))])
            r=r[(r>(i/sr)+2)&(r<(i+len(y))/sr-2)]
            if len(b)>1 and len(r)>1:
                dif=np.min(abs(r[:,None]-b[None,:]),axis=1)
                ratio=np.median(np.diff(b))/np.median(np.diff(r))
                result.append(dict(id=song['id'],key=s['key'],inst=s['instrument'],bpm2=b.tolist(),ref=r.tolist(),
                                   nearest_ms=np.median(dif)*1000,period_ratio=ratio))
                print(s['key'],s['instrument'],round(ratio,3),round(np.median(dif)*1000,1),flush=True)
    write(D/'beats.json',result)
if __name__=='__main__':run()
