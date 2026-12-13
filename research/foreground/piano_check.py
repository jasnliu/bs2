"""Unscored viability check only. No piano solo targets or pitch-accuracy claims."""
import sys
import soundfile as sf
from .panel import D,ROOT,read,write
from .matrix import gather,blocks,release,defaults
from foreground_v1.runtime import release_settings,create
from note_length_v1.stream import Blocks,config

def main():
    snap=read(D/'snapshot.json')
    song=next(s for s in snap['files'] if s['index']==4)
    # First run the complete song without metadata.
    with sf.SoundFile(song['path']) as f:
        sr=f.samplerate;size=len(f)
        result=gather(blocks(f),sr,policies=['v1','balanced'])
    sys.path.insert(0,str(ROOT/'scripts/ready'))
    from align_ready import process
    w=next(c for c in snap['candidates'] if c['melid']==184 and c['vid']==song['vid'])
    audit=process((song,w));assert audit['audit']=='accepted'
    # Log some emitted notes, not a grade. The full source is not shipped.
    out={}
    for name,(v,raw) in result.items():
        net=defaults() if name=='v1' else release_settings()
        rows=release(v,raw,sr,size,dict(notes=net))['notes']
        out[name]=[[round(a/sr,3),p,round(b/sr,3)] for a,b,p,_ in rows if 354<a/sr<420]
        print(name,len(out[name]),out[name][:5],flush=True)
    a=create(sr,role='piano');b=Blocks(sr,'bs2','both',config()['presets']['selected'])
    with sf.SoundFile(song['path']) as f:
        f.seek(354*sr);y=f.read(sr*10,dtype='float32',always_2d=True).mean(1)
    aa=list(a.feed(y))+a.finish();bb=list(b.feed(y))+b.finish()
    assert aa==bb and len(aa)>0
    write(D/'piano-check.json',dict(audit=audit,emitted=out,bypass_identical=len(aa)//2))
if __name__=='__main__':main()
