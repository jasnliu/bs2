import csv,json,hashlib,sys
from snapshot import DATA,ROOT,stat,sha
from pathlib import Path
from collections import defaultdict
def main():
    snap=json.loads((DATA/'snapshot.json').read_text());hashes={};dups=defaultdict(list)
    for f in snap['files']:
        p=Path(f['path'])
        if stat(p)!=f['stat']:raise RuntimeError(f'source changed: {p}')
        value=sha(p);assert stat(p)==f['stat'];hashes[f['vid']]=value;dups[value].append(f['vid'])
    rows=list(csv.DictReader((DATA/'manifest.csv').open()));splits=defaultdict(set)
    for r in rows:splits[hashes[r['vid']]].add(r['split'])
    cross=[k for k,v in splits.items() if len(v)>1]
    (DATA/'source_hashes.json').write_text(json.dumps(dict(files=hashes,duplicate_hashes={k:v for k,v in dups.items() if len(v)>1},byte_identical_cross_split=cross),indent=1)+'\n')
    if cross:raise RuntimeError('same source bytes across splits; results invalid')
    print(len(hashes),'snapshot file hashes; no byte-identical sources across splits')
if __name__=='__main__':main()
