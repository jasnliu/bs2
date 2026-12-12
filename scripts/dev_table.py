"""Regenerate the development comparison table from saved machine scores."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
def agg(name):
 p=ROOT/'runs'/name/'summary.json';return json.loads(p.read_text())['aggregate'] if p.exists() else None
def build():
 core=[]
 for n in ['dev1-peak','dev1-comb','dev1-voice','dev1-slow','dev1-net','dev1-net-slow','dev2-gm','dev2-gm-slow','dev3-real','dev3-real-slow','dev4-voice','dev4-slow','dev4-samba','dev4-samba-slow','dev4-blend','dev4-focus','dev5-scene','dev5-scene-hybrid','dev5-scene-edge','dev5-scene-slow','dev6-ridge','dev6-ridge-tight','dev6-ridge-slow','dev7-line','dev7-line-open','dev7-line-slow','dev8-band','dev8-band-slow','dev9b-attack','dev9b-attack-slow','dev10-swift','dev10-stem','dev10-stem-open','dev10-attack-stem','dev10-swift-stem','dev11-concert','dev11-concert-fast','dev11-concert-slow','dev12-tuned','dev12-tuned-fast','dev12-tuned-slow','dev13-select','dev13-select-fast','dev13-select-slow','dev-hs2-line']:
  a=agg(n)
  if a:core.append((n,a))
 md=['# Development experiments','', 'These are selection data, not independent final results. The first series has 182 WJD notes; the expanded series adds 65 on Brown/Jordu and has 247. Do not compare raw counts across different denominators. Deliveries are estimated from block arrival plus measured computation and queues (no microphone). Rest extras are conservatively away from annotated sounding spans, not audited source labels.','', '| Run | Joint | Extras | Misses | Correct / pitch-matched | Rest extras | Correct repeats | Input-to-decision & compute median / p95 ms |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for n,a in core:md.append(f"| [{n}](../runs/{n}/summary.json) | {a['joint']}/{a['verified']} | {a['extras']} | {a['misses']} | {a['joint']}/{a['pitched_matches']} | {a['rest_extras']} | {a['repeat_correct']}/{a['repeat_targets']} | {a['latency_ms']['p50']:.0f}/{a['latency_ms']['p95']:.0f} |")
 md+=['','## Non-horn tradeoffs','', 'Each cell: joint / denominator, plus extras; p95 delivery in ms. Different conditions for the same bass notes are not independent takes.','', '| Profile | Guitar with comp | Bass clean | Bass with comp and kit |','|---|---|---|---|']
 for version,p in [(5,'blend'),(5,'focus'),(5,'scene'),(5,'scene-hybrid'),(6,'ridge'),(6,'ridge-tight'),(6,'ridge-slow'),(7,'line'),(7,'line-open'),(7,'line-slow'),(8,'band'),(8,'band-slow'),('9b','attack'),('9b','attack-slow'),(10,'swift'),(10,'stem'),(10,'stem-open'),(10,'attack-stem'),(10,'swift-stem'),(11,'concert'),(11,'concert-fast'),(11,'concert-slow'),(12,'tuned'),(12,'tuned-fast'),(12,'tuned-slow'),(13,'select'),(13,'select-fast'),(13,'select-slow')]:
  cells=[]
  for cond in ['guitar-mix','bass-clean','bass-drums']:
   a=agg(f'stress{version}-{cond}-{p}');cells.append(f"{a['joint']}/{a['verified']}, +{a['extras']}; {round(a.get('latency_ms',{}).get('p95',0)) if a.get('latency_ms') else 'n/a'} ms" if a else 'not run')
  md.append('| '+' | '.join([p,*cells])+' |')
 (ROOT/'research/DEVELOPMENT.md').write_text('\n'.join(md)+'\n')
if __name__=='__main__':build()
