"""Read-only WJD audit; selection does not inspect predictions."""
from collections import Counter,defaultdict
from pathlib import Path
import csv, json, hashlib, sqlite3, re, math
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'runs/foreground-v1'
PRE=ROOT/'data/ready_v2'
DB=ROOT/'data/wjd/raw/wjazzd.db'
STEMS=ROOT.parent/'bs3/data/training-v2'
def read(path):
    return json.loads(path.read_text())
def write(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def songs(split):
    return [s for s in read(D/'panel.json') if s['split']==split]
def connect():
    return sqlite3.connect(f'file:{DB}?mode=ro',uri=True)
def notes(s):
    with connect() as c:
        return [dict(t=t*s['scale']+s['shift'],p=math.floor(p+.5),dur=d*s['scale'])
                for t,p,d in c.execute('select onset,pitch,duration from melody where melid=? order by onset',(s['melid'],))]
def audit():
    old=read(PRE/'source_hashes.json')['files'];snap=read(D/'snapshot.json')
    assert snap['db_sha256']==read(PRE/'snapshot.json')['db_sha256']==sha(DB)
    files={f['vid']:f for f in snap['files']}
    hashes={v:sha(Path(f['path'])) for v,f in files.items()}
    assert all(hashes[v]==h for v,h in old.items())
    write(D/'hashes.json',hashes)
    print(len(hashes),'checked,',len(old),'historical hashes verified',flush=True)
def make():
    snap=read(D/'snapshot.json'); hashes=read(D/'hashes.json')
    files={f['vid']:f for f in snap['files']}
    prev=read(PRE/'snapshot.json')
    old={s['vid'] for s in prev['files']}
    tracks={s['trackid'] for s in prev['candidates']}
    past={(s['vid'],int(s['melid'])):s for s in csv.DictReader((PRE/'manifest.csv').open())}
    credits={(r['artist'].casefold(),r['title'].casefold()) for r in prev['files']}
    # Both parent add-ons were developed with these takes. Group by track too.
    used=[s for s in read(ROOT.parent/'bs4/data/audit/manifest.json') if s['role'] in ('train','development')]
    usedvid={r['vid'] for r in used};usedtracks={r['trackid'] for r in used}
    reject=[];panel={};bytrack=defaultdict(set);byhash=defaultdict(set)
    c=connect()
    for line in (D/'audit.jsonl').read_text().splitlines():
        r=json.loads(line);v=r['vid'];i=r['melid'];f=files[v];prevrow=past.get((v,i))
        reason=None
        if r['audit']!='accepted':reason=r['audit']
        elif v in old:
            if not prevrow:reason='not in old manifest'
            else:
                split=prevrow['split']
                assert all(abs(float(prevrow[k])-r[k])<1e-7 for k in ('scale','shift'))
        elif (r['trackid'] in tracks or hashes[v] in {hashes[t] for t in old} or
              (f['artist'].casefold(),f['title'].casefold()) in credits):reason='earlier alias'
        else:split='later'
        if not reason and split!='train' and (v in usedvid or r['trackid'] in usedtracks):
            reason='prior add-on training or tuning'
        if reason:
            reject.append([v,i,reason]);continue
        s={k:r[k] for k in ('melid','performer','instrument','trackid','scale','shift','title')}
        rr=notes(s);s['n']=len(rr);s['first']=rr[0]['t'];s['end']=rr[-1]['t']+rr[-1]['dur']
        if s['first']<0 or s['end']>f['frames']/f['sr']:
            reject.append([v,i,'incomplete audio']);continue
        s['key']=f'm{i:03d}'
        lineup=c.execute('select lineup from track_info where trackid=?',(r['trackid'],)).fetchone()[0] or ''
        s['piano_credit']=bool(re.search(r'\b(?:p|pno|piano|ep)\b',lineup.lower()))
        song=panel.setdefault(v,dict(id=f"{f['index']:03}",vid=v,split=split,path=f['path'],sha256=hashes[v],
                                      sr=f['sr'],frames=f['frames'],solos=[]))
        assert song['split']==split
        song['solos'].append(s)
        bytrack[s['trackid']].add(split);byhash[hashes[v]].add(split)
    assert all(len(g)==1 for g in [*bytrack.values(),*byhash.values()])
    out=list(panel.values())
    for song in out:song['solos'].sort(key=lambda s:s['first'])
    for split in ('train','val','held','later'):
        g=[s for s in out if s['split']==split]
        q=[a for s in g for a in s['solos']]
        print(split,len(g),len(q),sum(a['n'] for a in q),Counter(a['instrument'] for a in q),
              'piano credit',sum(a['piano_credit'] for a in q),'overlaps',[(u['id'],a['key'],b['key']) for u in g
                 for a,b in zip(u['solos'],u['solos'][1:]) if a['end']>b['first']])
    assert len({s['melid'] for u in out for s in u['solos']})==sum(len(u['solos']) for u in out)
    write(D/'panel.json',out);write(D/'excluded.json',reject)
    print(Counter(r[-1] for r in reject))
if __name__=='__main__':
    audit();make()
