"""Independent non-horn stress set; controlled mixtures, NOT WJD or one ensemble take."""
import sys,io,csv,json,zipfile,hashlib
from pathlib import Path
import numpy as np,soundfile as sf
root=Path(__file__).resolve().parents[1];d=root/'data/guitar';dest=d/'derived'
tracks=[('03_Jazz1-200-B','dev'),('05_Jazz1-130-D','held'),('05_Jazz1-200-B','held')]
def main():
    dest.mkdir(exist_ok=True,parents=True)
    for n,h in [('annotation.zip','b39b78e63d3446f2e54ddb7a54df9b10'),('audio_mono-mic.zip','275966d6610ac34999b58426beb119c3')]:
        with (d/'raw'/n).open('rb') as f:
            assert hashlib.file_digest(f,'md5').hexdigest()==h,n
    with (d/'raw/Drum_beat.ogg').open('rb') as f:assert hashlib.file_digest(f,'sha1').hexdigest()=='2128861dbdcdf7829ee4865127758f119c6abe6c'
    ann=zipfile.ZipFile(d/'raw/annotation.zip');audio=zipfile.ZipFile(d/'raw/audio_mono-mic.zip')
    drum,dr=sf.read(d/'raw/Drum_beat.ogg',dtype='float32',always_2d=True);drum=drum.mean(axis=1)
    def level(x):return np.sqrt(np.mean(x**2))+.000001
    rows={k:[] for k in ['clean','mix','drums']}
    for track,split in tracks:
        a=json.loads(ann.read(track+'_solo.jams'))
        notes=sorted([dict(t=v['time'],dur=v['duration'],p=int(np.floor(v['value']+.5))) for ns in a['annotations'] if ns['namespace']=='note_midi' for v in ns['data']],key=lambda v:v['t'])
        # Conservative whole-clip screen (not cutting bad notes after scoring). Inter-string release tails
        # can overlap briefly, but no simultaneous/closely doubled attacks or overlapping sustained voices.
        assert all(b['t']-a['t']>=.045 and min(a['t']+a['dur']-b['t'],b['dur'])<=.075 for a,b in zip(notes,notes[1:]))
        y,sr=sf.read(io.BytesIO(audio.read(track+'_solo_mic.wav')),dtype='float32')
        comp,cr=sf.read(io.BytesIO(audio.read(track+'_comp_mic.wav')),dtype='float32');assert sr==cr==dr
        comp=np.pad(comp,(0,max(0,len(y)-len(comp))))[:len(y)]
        band=comp*level(y)/level(comp)*.63;kit=np.resize(drum,len(y));kit=kit*level(y)/level(kit)
        for name,x in [('clean',y),('mix',y+band),('drums',y+band+kit*1.413)]:
            f=dest/(track+'-'+name+'.wav');sf.write(f,x*.88/max(.001,max(abs(x))),sr,subtype='FLOAT')
            j=dest/(track+'.ref.json');j.write_text(json.dumps(dict(intervals=[[0,len(y)/sr]],notes=notes),indent=1)+'\n')
            rows[name].append(dict(key=track,split=split,audio=str(f.relative_to(root)),reference=str(j.relative_to(root)),source='GuitarSet v1.1.0; same player and lead sheet, independent solo and comp takes',condition=name))
    for name,v in rows.items():
        with (d/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,v[0]);w.writeheader();w.writerows(v)
if __name__=='__main__':main()
