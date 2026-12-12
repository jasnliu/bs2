"""Post-freeze diagnostic only. Does not select the profile, time map, split, or headline tolerance."""
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from bs2.score import score
from evaluate import summary
def main():
 d=ROOT/'runs'/sys.argv[1];rows=[r for r in csv.DictReader(open(ROOT/'data/wjd/manifest.csv')) if r['split']=='held'];out={}
 for ms in [25,50,75]:
  results=[]
  for r in rows:
   rf=json.loads((ROOT/r['reference']).read_text());ev=json.loads((d/(Path(r['audio']).stem+'.events.json')).read_text())['events'];results.append(score(rf['notes'],ev,rf['intervals'],tol=ms/1000))
  out[str(ms)]=summary(results)
 (d/'sensitivity.json').write_text(json.dumps(out,indent=2));print([(k,v['joint'],v['extras']) for k,v in out.items()])
if __name__=='__main__':main()
