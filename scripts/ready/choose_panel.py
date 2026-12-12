"""Pick panel without note outcomes: stable hash, round-robin foreground players, distinct videos per family."""
import csv,hashlib,json,sys
from collections import defaultdict
from snapshot import ROOT,DATA
sys.path.insert(0,str(ROOT))
from readyline.features import FAMILY
rows=list(csv.DictReader((DATA/'manifest.csv').open()))
def pick(rows,n):
    best=sorted(rows,key=lambda r:hashlib.sha256(('ready2panel|'+r['vid']+'|'+r['key']).encode()).digest())
    chosen=[];seen=set();artists=set()
    for rerun in (False,True):
        for r in best:
            if len(chosen)>=n:break
            if r['vid'] in seen or not rerun and r['performer'] in artists:continue
            chosen.append(r);seen.add(r['vid']);artists.add(r['performer'])
    return chosen
if __name__=='__main__':
    panel=[]
    for split in ('val','held'):
        for family,n in dict(sax=5,trumpet=4,trombone=2,clarinet=2,guitar=2).items():
            for r in pick([r for r in rows if r['split']==split and FAMILY[r['instrument']]==family and r['status']=='accepted' and float(r['seconds'])>=16],n):
                dur=float(r['seconds']);start=round((dur-14)*.35,3) # 14s input; evaluate central ten seconds, including rests
                panel.append(dict(**r,cut=start,lo=2,hi=12,family=family))
    (DATA/'panel.json').write_text(json.dumps(panel,indent=1)+'\n');print([(r['split'],r['key'],r['family']) for r in panel])
