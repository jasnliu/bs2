"""Build evaluation copies and their annotations from untouched original bytes. No model imports."""
import csv,json,sqlite3
from pathlib import Path
import numpy as np,soundfile as sf
from fetch_wjd import SOURCES,root
from align import DB,loadrefs
raw=root/'data/wjd/raw';dest=root/'data/wjd/derived'
# start/end in supplied audio file; local seconds = database melody.onset * scale + shift.
SETS=[
 ('pepper-intro',1,'dev','test_sisa.wav',0,None,0.,1.),
 ('pepper-fast',1,'dev','anthropology.wav',0,None,-42.185,1.),
 ('coleman',340,'dev','showcase.wav',0,10,-101.405,1.),
 ('ory',262,'dev','gut-bucket.mp3',0,None,75.23,1.014),
 ('armstrong',295,'dev','gut-bucket.mp3',0,None,115.86,1.014),
 ('coltrane',227,'held','showcase.wav',20,30,-115.53,1.),
 ('morgan',276,'held','showcase.wav',40,50,-63.65,1.),
 ('dodds',239,'held','my-heart.mp3',0,None,62.385,1.048),
 ('brown', 92, 'dev', 'audiolabs/CliffordBrown_Jordu_PREFINAL_input.mp3', 0, None, 0.015, 1.0),
 ('trane-blue', 218, 'held', 'audiolabs/JohnColtrane_BlueTrain_PREFINAL_input.mp3', 0, None, 0.01, 1.0),
 ('fuller', 102, 'held', 'audiolabs/CurtisFuller_BlueTrain_PREFINAL_input.mp3', 0, None, 0.01, 1.0),
 ('bechet', 377, 'held', 'audiolabs/SidneyBechet_Summertime_PREFINAL_input.mp3', 0, None, 0.015, 1.0)]
def main():
    c=sqlite3.connect(DB);rows=[];dest.mkdir(parents=True,exist_ok=True)
    for key,id,split,file,start,end,shift,scale in SETS:
        with sf.SoundFile(raw/file) as f:
            rate=f.samplerate;f.seek(round(start*rate));n=-1 if end is None else round(end*rate)-f.tell()
            channels=f.read(n,dtype='float32',always_2d=True)
            # In this demonstration the left channel is a feature sonification. Never sum it in.
            sig=channels[:,1] if file.startswith('audiolabs/') else channels.mean(axis=1)
        # One identical asset per original file/range, not one seek-per-solo for transcription.
        audio='gut-bucket' if file=='gut-bucket.mp3' else key
        out=dest/(audio+'.wav')
        if not out.exists():sf.write(out,sig,rate,subtype='FLOAT')
        else:
            existing,oldrate=sf.read(out,dtype='float32')
            if oldrate!=rate or not np.array_equal(existing,sig):raise ValueError(f'{out} differs from source; refusing replacement')
        length=len(sig)/rate
        notes=loadrefs(c,id)
        ref=[dict(t=float(t*scale+shift),p=None if key=='dodds' else int(np.floor(p+.5)),wjd_pitch=float(p),dur=float(d*scale))
             for t,p,d in notes if 0<=t*scale+shift<length]
        if key in ('pepper-intro','ory','armstrong','dodds') or file.startswith('audiolabs/'):
            lo=max(0.,ref[0]['t']-.05);hi=min(length,ref[-1]['t']+ref[-1]['dur']+.05)
        else:lo=0.;hi=length
        js=dest/(key+'.ref.json');js.write_text(json.dumps({'intervals':[[lo,hi]],'notes':ref},indent=1)+'\n')
        performer,title,inst,track,artist,rec,date,origin=c.execute('''select s.performer,s.title,s.instrument,s.trackid,r.artist,r.recordtitle,t.recordingdate,i.solostart_sec from solo_info s join track_info t on t.trackid=s.trackid join record_info r on r.recordid=s.recordid join transcription_info i using(melid) where s.melid=?''',(id,)).fetchone()
        rows.append(dict(key=key,release='2.1 / schema 2.2',melid=id,trackid=track,performer=performer,title=title,instrument=inst,record=rec,date=date,split=split,
                         source=SOURCES[file][0],raw=str((raw/file).relative_to(root)),source_start_s=start,source_end_s=start+length,wjd_solostart_s=origin,
                         wjd_time_at_clip_zero_s=-shift/scale,wjd_to_clip_scale=scale,wjd_to_clip_shift_s=shift,
                         audio=str(out.relative_to(root)),reference=str(js.relative_to(root)),eligible_from_s=lo,eligible_to_s=hi,notes=len(ref),pitch_verified='no' if key=='dodds' else 'WJD',status='onset-only: speed and pitch differ' if key=='dodds' else 'matched'))
    with (root/'data/wjd/manifest.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    print([(r['key'],r['notes'],r['split']) for r in rows])
if __name__=='__main__':main()
