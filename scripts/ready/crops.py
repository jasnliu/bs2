"""Create immutable 22.05 kHz mono evaluation files, plus exact original sample coordinates."""
import csv,hashlib,json,sqlite3,math
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,soundfile as sf
from scipy.signal import resample_poly
from snapshot import DATA,DB,ROOT,stat
def assignment(name):
    n=int(hashlib.sha256(('ready2-role|'+name).encode()).hexdigest()[:8],16)%100
    return 'held' if n<22 else 'val' if n<36 else 'train'
def main():
    x=json.loads((DATA/'snapshot.json').read_text());files={f['vid']:f for f in x['files']};audit=[json.loads(s) for s in (DATA/'audit.jsonl').read_text().splitlines()]
    rank={'train':0,'val':1,'held':2};accepted=[r for r in audit if r['audit'] in ('accepted','onset only: pitch transfer uncertain')]
    # Connected components prevent aliases and different solos on the same recording crossing splits.
    parent={}
    def root(k):
        if k not in parent:parent[k]=k
        if parent[k]!=k:parent[k]=root(parent[k])
        return parent[k]
    def union(a,b):parent[root(a)]=root(b)
    for r in accepted:
        union(r['vid'],('track',r['trackid']));f=files[r['vid']];union(r['vid'],('credit',f['artist'].casefold(),f['title'].casefold()))
    splits=defaultdict(lambda:'train')
    for r in accepted:
        k=root(r['vid']);splits[k]=max((splits[k],assignment(r['performer'])),key=rank.get)
    # Never test a new solo in an already exposed take via duplicate source ID.
    oldvid={r['vid'] for r in x['candidates'] if r['status']=='previously exposed take'}
    oldcomp={root(v) for v in oldvid}
    used=set();rows=[];skip=[];c=sqlite3.connect(f'file:{DB}?mode=ro',uri=True);dst=DATA/'derived';dst.mkdir(exist_ok=True)
    for r in sorted(accepted,key=lambda a:(a['jt'] is None,files[a['vid']]['index'],a['melid'])):
        key=f"m{r['melid']:03d}";vid=r['vid'];f=files[vid]
        if root(vid) in oldcomp or r['melid'] in used:skip.append([key,vid,'previously exposed take or duplicate solo']);continue
        used.add(r['melid']);notes=c.execute('select onset,pitch,duration from melody where melid=? order by onset',(r['melid'],)).fetchall()
        mapped=[dict(t=t*r['scale']+r['shift'],p=int(np.floor(p+.5)) if r['audit']=='accepted' else None,dur=d*r['scale']) for t,p,d in notes]
        sr=f['sr'];first=mapped[0]['t'];end=mapped[-1]['t']+mapped[-1]['dur'];i=max(0,math.floor((first-1.25)*sr));j=min(f['frames'],math.ceil((end+1.25)*sr))
        if first<0 or end>f['frames']/sr:skip.append([key,vid,'solo not fully present']);continue
        assert f['stat']==stat(Path(f['path']))
        with sf.SoundFile(f['path']) as wav:
            wav.seek(i);y=wav.read(j-i,dtype='float32',always_2d=True).mean(1)
        rate=22050;g=math.gcd(sr,rate);sig=resample_poly(y,rate//g,sr//g)
        # Fixed rational-phase offline conversion of the recording itself; this does not warp performed time.
        wav=dst/(key+'.wav');sf.write(wav,sig,rate,subtype='FLOAT')
        ref=dst/(key+'.json');z=i/sr
        for n in mapped:n['t']-=z
        ref.write_text(json.dumps(dict(notes=mapped,intervals=[[max(0.,first-z-.05),min(len(sig)/rate,end-z+.05)]],source_zero=z)))
        rows.append(dict(key=key,melid=r['melid'],trackid=r['trackid'],vid=vid,performer=r['performer'],title=r['title'],instrument=r['instrument'],split=splits[root(vid)],artist_split=assignment(r['performer']),match=r['match'],status=r['audit'],scale=r['scale'],shift=r['shift'],transfer_cents=r['transfer_cents'],source_start_frame=i,source_end_frame=j,source_rate=sr,seconds=round(len(sig)/rate,4),notes=len(mapped),audio=str(wav.relative_to(ROOT)),reference=str(ref.relative_to(ROOT)),pcm_hash=hashlib.sha256(sig.astype('<f4').tobytes()).hexdigest()))
    with (DATA/'manifest.csv').open('x') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    (DATA/'crop_skips.json').write_text(json.dumps(skip));print('crops',len(rows),Counter(r['split'] for r in rows),sum(r['notes'] for r in rows),'notes')
if __name__=='__main__':main()
