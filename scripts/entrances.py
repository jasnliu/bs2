"""Focused entrance/rest diagnostic in addition to all-note scoring; does not adjust any grade."""
import sys,csv,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];dest=Path(sys.argv[1]).resolve();rows=list(csv.DictReader(open(root/sys.argv[2])));out=[]
for r in rows:
 js=dest/(r['key']+'.score.json')
 if not js.exists():continue
 rf=json.loads((root/r['reference']).read_text());sc=json.loads(js.read_text());notes=rf['notes'];ev=json.loads((dest/(Path(r['audio']).stem+'.events.json')).read_text())['events']
 if 'switch' in rf and rf['switch'] is not None:lo=rf['switch'];kind='artificial guitar to bass'
 elif 'section' in rf:
  lo=rf['section'][0];kind='studio role section, onset/pitch reference AMT'
 else:lo=rf['intervals'][0][0];kind='first available annotated onset; may be excerpt not a real entrance'
 cand=[n for n in notes if n['t']>=lo-1e-7 and any(a<=n['t']<b for a,b in rf['intervals'])]
 if not cand:continue
 x=cand[0];m=next((q for q in sc['details'] if abs(q['t']-x['t'])<1e-6 and q['kind']!='extra'),None)
 if not m:continue
 def is_extra_before(t):return any(abs(z['t']-t)<1.e-8 and z['kind']=='extra' for z in sc['details'])
 false=[p for p in ev if lo<=p['t']<x['t']-.05 and is_extra_before(p['t'])]
 # Extras near the actual entrance, irrespective of whether a time match was also found.
 near=[z['t'] for z in sc['details'] if z['kind']=='extra' and max(lo,x['t']-.05)<=z['t']<x['t']+.15]
 out.append(dict(key=r['key'],kind=kind,boundary=lo,first_ref=x['t'],p=x['p'],outcome=m['kind'],false_before_first=len(false),extra_near_first=len(near),later_note_not_credited=True))
(dest/'entrances.json').write_text(json.dumps(out,indent=1));print([(v['key'],v['outcome'],v['false_before_first']) for v in out])
