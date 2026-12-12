"""Independent pulse checks on original-audio crops; never input the clicks to a model or change a reference."""
import csv,json,sys,sqlite3,os
from pathlib import Path
import numpy as np,soundfile as sf
from snapshot import DATA,ROOT,DB
sys.path.insert(0,str(ROOT.parent/'bpm2'));from metronome import detect_beats
def main():
    rows=json.loads((DATA/'panel.json').read_text());c=sqlite3.connect(f'file:{DB}?mode=ro',uri=True);results=[];seen=set()
    for r in rows:
        k=r['split'],r['family']
        if k in seen:continue
        seen.add(k);y,sr=sf.read(ROOT/r['audio'],dtype='float32',always_2d=True)
        b=detect_beats(y,sr);z=int(r['source_start_frame'])/int(r['source_rate']);rr=np.array([x[0] for x in c.execute('select onset from beats where melid=? order by onset',(r['melid'],))])*float(r['scale'])+float(r['shift'])-z
        rr=rr[(rr>2)&(rr<len(y)/sr-2)];near=np.min(np.abs(rr[:,None]-b[None,:]),axis=1)
        results.append(dict(key=r['key'],split=r['split'],family=r['family'],model_times=b.tolist(),wjd_quarters=rr.tolist(),abs_nearest_p50_ms=round(1000*np.median(near),1),period_ratio=round(np.median(np.diff(b))/np.median(np.diff(rr)),3)))
    (DATA/'beat_checks.json').write_text(json.dumps(results,indent=1)+'\n')
if __name__=='__main__':main()
