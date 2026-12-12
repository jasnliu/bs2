"""Read only completed public names in the side job's output. Never enumerate staging trees."""
import argparse,csv,hashlib,json,re,sqlite3,struct,time,unicodedata
from datetime import datetime,timezone
from pathlib import Path
import soundfile as sf
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[2];DATA=ROOT/'data/ready_v2';DB=ROOT/'data/wjd/raw/wjazzd.db'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ri(s):return re.sub(r'[^a-z0-9]','',unicodedata.normalize('NFKD',s or '').encode('ascii','ignore').decode().lower())
def stat(p):
    s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--folder',type=Path,default=ROOT.parent/'data');ap.add_argument('--out',type=Path,default=DATA/'snapshot.json');args=ap.parse_args()
    if args.out.exists():raise SystemExit('snapshot exists; choose new output')
    links={l.strip().split('v=')[-1] for l in (ROOT/'links.txt').read_text().splitlines()};files=[];todos=[];seen={};skip=[];t0=time.time()
    jt=defaultdict(dict)
    for r in csv.DictReader((DATA/'meta/jazztube.csv').open()):
        jt[r['youtube_id']][int(r['melid'])]=float(r['solo_start_sec'])
    c=sqlite3.connect(f'file:{DB}?mode=ro',uri=True);c.row_factory=sqlite3.Row
    rows={r['melid']:dict(r) for r in c.execute('select s.melid,s.trackid,s.performer,s.title,s.instrument,s.solopart,r.artist,i.solostart_sec,t.recordingdate from solo_info s join transcription_info i using(melid) join record_info r on r.recordid=s.recordid join track_info t on t.trackid=s.trackid')}
    old={int(r['trackid']) for r in csv.DictReader((ROOT/'data/wjd/manifest.csv').open())}
    for p in sorted(args.folder.glob('*.wav')):
        m=re.fullmatch(r'(\d+) - (.*?) - (.*?) \[([A-Za-z0-9_-]{11})\]\.wav',p.name)
        if not m or p.is_symlink() or not p.is_file():skip.append([p.name,'unexpected name/type']);continue
        index,title,artist,vid=m.groups()
        if vid not in links:skip.append([p.name,'not in links.txt']);continue
        if vid in seen:skip.append([p.name,'duplicate video ID']);continue
        s=stat(p)
        with p.open('rb') as f:
            header=f.read(12)
        if (s[-1]/1e9>t0-3 or header[:4]!=b'RIFF' or header[8:]!=b'WAVE' or struct.unpack('<I',header[4:8])[0]+8!=s[2]):
            skip.append([p.name,'recent or RIFF byte count not final']);continue
        info=sf.info(p)
        with sf.SoundFile(p) as f:f.seek(info.frames-1);assert len(f.read(1))==1
        if stat(p)!=s:skip.append([p.name,'changed during read']);continue
        byname=[i for i,r in rows.items() if ri(r['title'])==ri(title) and any(x and (x in ri(artist) or ri(artist) in x) for x in (ri(r['performer']),ri(r['artist'])))]
        seeds=set(jt[vid])|set(byname)
        # Propagate track-level match to other soloists on the same take.
        tracks={rows[i]['trackid'] for i in seeds if i in rows}
        candidates=[i for i,r in rows.items() if r['trackid'] in tracks]
        if not candidates:
            # Fallback for different credits: require unique title recording; still must pass the acoustic clock.
            hits=[i for i,r in rows.items() if ri(r['title'])==ri(title)]
            if len({rows[i]['trackid'] for i in hits})==1:candidates=hits
        obj=dict(index=int(index),vid=vid,path=str(p.resolve()),title=title,artist=artist,frames=info.frames,sr=info.samplerate,channels=info.channels,stat=s)
        seen[vid]=p;files.append(obj)
        for i in sorted(candidates):
            r=rows[i];status=('previously exposed take' if r['trackid'] in old else ('excluded instrument' if r['instrument'] in ('p','vib') else 'candidate'))
            todos.append(dict(**r,vid=vid,jt=jt[vid].get(i),match='published video+solo' if i in jt[vid] else 'metadata candidate',status=status))
    args.out.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),links_sha256=sha(ROOT/'links.txt'),db_sha256=sha(DB),mapping_sha256=sha(DATA/'meta/jazztube.csv'),files=files,skips=skip,candidates=todos),indent=1)+'\n')
    print(len(files),'unique completed files;',len(todos),'candidate solos;',Counter(r['status'] for r in todos),'; skipped files',len(skip))
if __name__=='__main__':main()
