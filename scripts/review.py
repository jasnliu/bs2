"""Build a local listening queue. Never autoplays, sends audio elsewhere or changes a reference."""
import sys,json,csv,html,os,sqlite3
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];run=Path(sys.argv[1]).resolve();manifest=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'data/wjd/manifest.csv'
rows=list(csv.DictReader(open(manifest)));c=sqlite3.connect(ROOT/'data/wjd/raw/wjazzd.db');items=[];seen=set()
def item(r,t,reason,text):
 k=r['key'],round(t,3)
 if k in seen:return
 seen.add(k);items.append(dict(t=t,key=r['key'],reason=reason,description=text,url=os.path.relpath(ROOT/r['audio'],run)))
for r in rows:
 s=run/(r['key']+'.score.json')
 if not s.exists():continue
 score=json.loads(s.read_text());det=score['details'];rf=json.loads((ROOT/r['reference']).read_text())
 if 'melid' in r:
  lo,hi=rf['intervals'][0]
  for t,p,d,mod in c.execute("select onset,pitch,duration,f0_mod from melody where melid=? and coalesce(f0_mod,'') not in ('','vibrato')",(int(r['melid']),)):
   t=t*float(r['wjd_to_clip_scale'])+float(r['wjd_to_clip_shift_s'])
   if lo<=t<hi:item(r,t,'annotated '+mod,f'WJD pitch {p:g}; review grouping before accepting any alternative.')
 for cate,v in [('wrong pitch',[v for v in det if v['kind']=='pitch']),('miss',[v for v in det if v['kind']=='miss']),('rest extra',[v for v in det if v['kind']=='extra' and v['rest']]),('within-note extra',[v for v in det if v['kind']=='extra' and not v['rest']])]:
  for a in v[::max(1,len(v)//4)][:4]:item(r,a['t'],cate,f"Label/extra pitch {a['p']}; MIDI at matched onset: {a.get('prediction',{}).get('p','—')}.")
(run/'review-queue.json').write_text(json.dumps(items,indent=2))
s=['<!doctype html><meta charset="utf-8"><title>bs2 listening queue</title><style>body{max-width:62em;margin:2em auto;font:16px system-ui}button{margin:.25em}li{margin:.45em 0}audio{position:sticky;top:0;width:100%}</style><h1>Reference and detection review</h1><p>Original ensemble only. Buttons play a short window surrounding the labeled time. No automatic relabels. A bend with two defensible readings needs independent listening and a documented interval.</p><audio controls id="sound"></audio><ol>']
for i in items:
 s.append('<li><button data-t="%.6f" data-url="%s">Listen</button> <b>%s · %.3f s</b> — %s. %s</li>'%(i['t'],html.escape(i['url'],quote=True),html.escape(i['key']),i['t'],html.escape(i['reason']),html.escape(i['description'])))
s.append('''</ol><script>const a=document.querySelector("audio");let end=Infinity;a.ontimeupdate=()=>{if(a.currentTime>=end)a.pause()};document.querySelectorAll("button").forEach(b=>b.onclick=()=>{const t=+b.dataset.t;end=t+1.1;const go=()=>{a.currentTime=Math.max(0,t-.7);a.play()};if(a.getAttribute("src")!==b.dataset.url){a.onloadedmetadata=go;a.src=b.dataset.url}else go()});</script>''')
(run/'review.html').write_text('\n'.join(s));print(len(items),'local review candidates')
