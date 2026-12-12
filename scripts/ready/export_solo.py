"""Transcribe a prepared real solo crop; optionally write its MIDI on the full recording's sample-zero clock."""
import argparse,csv,sys,json
from pathlib import Path
from snapshot import ROOT,DATA
sys.path.insert(0,str(ROOT))
from readyline.transport import process,ROLES
from bs2.io import write_midi
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('melid',type=int);ap.add_argument('-o','--output',type=Path,required=True);ap.add_argument('--clock',choices=('source','crop'),default='source');ap.add_argument('--soloist',choices=ROLES,default='auto');ap.add_argument('--json',type=Path);a=ap.parse_args()
    dest=[x for x in (a.output,a.json) if x is not None]
    if len({p.resolve() for p in dest})!=len(dest) or any(p.exists() or p.is_symlink() or p.resolve().is_relative_to((ROOT.parent/'data').resolve()) for p in dest):ap.error('choose distinct new outputs outside the shared audio directory')
    rs=[r for r in csv.DictReader((DATA/'manifest.csv').open()) if int(r['melid'])==a.melid]
    if len(rs)!=1:ap.error('no uniquely audited and prepared crop for this melid')
    r=rs[0];offset=int(r['source_start_frame'])/int(r['source_rate']) if a.clock=='source' else 0.
    ev,info=process(ROOT/r['audio'],a.soloist)
    for e in ev:
        for k in ('t','ready','delivered'):e[k]+=offset
    for p in dest:p.parent.mkdir(parents=True,exist_ok=True)
    write_midi(ev,a.output)
    if a.json:a.json.write_text(json.dumps(dict(melid=a.melid,source_vid=r['vid'],audio=r['audio'],clock=a.clock,offset_s=offset,info=info,events=ev),indent=1)+'\n')
    print(f"{len(ev)} notes; {a.clock} clock, offset {offset:.6f}s; {a.output}")
if __name__=='__main__':main()
