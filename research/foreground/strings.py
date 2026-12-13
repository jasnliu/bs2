"""Non-horn diagnostics. Same examples across conditions, not WJD or independent replicas."""
import csv
from collections import Counter
import soundfile as sf
from .controls import evaluate
from .panel import ROOT, D, read, write

def run():
    report={}
    for group in ('guitar','bass'):
        for condition in ('clean','drums'):
            rows={}
            with (ROOT/'data'/group/(condition+'.csv')).open() as f:
                for r in csv.DictReader(f):
                    if r['split']!='held':continue
                    ref=read(ROOT/r['reference']);lo,hi=ref['intervals'][0]
                    x,sr=sf.read(ROOT/r['audio'],dtype='float32')
                    rows[r['key']]=evaluate(x,sr,ref['notes'],lo,hi)
            report[group+'-'+condition]=rows
            for v in ('v1','balanced'):
                s=Counter()
                for z in rows.values():s.update(z[v])
                print(group,condition,v,len(rows),s['joint'],s['N'],s['extras'],s['attacks'],s['rests'],flush=True)
    write(D/'strings.json',report)
if __name__=='__main__':run()
