import csv,sqlite3
from pathlib import Path
R=Path(__file__).resolve().parents[1];included={int(a['melid']) for a in csv.DictReader(open(R/'data/wjd/manifest.csv'))}
db=sqlite3.connect(R/'data/wjd/raw/wjazzd.db')
with (R/'data/wjd/skipped.csv').open('w') as f:
 w=csv.writer(f);w.writerow(('melid','performer','title','reason'))
 for i,p,t,inst in db.execute('select melid,performer,title,instrument from solo_info order by melid'):
  if i not in included:w.writerow((i,p,t,'out of scope: piano solo' if inst in ('p','pno') else 'exact authorized ensemble take or excerpt not paired in this release; no MIDI rendering substituted'))
 for p,t in [('Michael Brecker','African Skies'),('Buddy DeFranco','Autumn Leaves'),('Frank Rosolino','Moonlight in Vermont')]:w.writerow(('',p,t,'named original excerpt in Gomez demo; no independently matching WJD reference confirmed'))
