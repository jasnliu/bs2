"""Select exclusively by validation. A single network shared by auto and cue modes."""
import json,sys,hashlib,shutil,csv
from pathlib import Path
from snapshot import ROOT,DATA,sha
def main():
    models=['1000','1600','2200','k1000','k2100'];choices={}
    for key in models:
        a=json.loads((ROOT/'runs'/f'ready2-val-{key}/summary.json').read_text())
        b=json.loads((ROOT/'runs'/f'ready2-loudval-{key}/summary.json').read_text());per={}
        for mode in ('auto','cue'):
            z=[]
            for k,v in a.items():
                if not k.startswith(mode+':') or k not in b:continue
                val=.75*v['exact_f1']+.25*b[k]['exact_f1'];z.append((val,k,v,b[k]))
            top=max(z,key=lambda v:v[0]);per[mode]=dict(decoder='peak',threshold=float(top[1].split(':')[1]),transition=False,weighted=top[0],clean=top[2],loud=top[3])
        choices[key]=per
    key=max(models,key=lambda k:(choices[k]['auto']['weighted']+choices[k]['cue']['weighted'])/2)
    src=ROOT/'runs'/('ready2-fit-kit' if key.startswith('k') else 'ready2-fit')/f"model-{key.lstrip('k')}.onnx";dest=ROOT/'models/readyline-v2.onnx';cf=ROOT/'models/readyline-v2.json'
    if dest.exists() or cf.exists():raise RuntimeError('already frozen, choose a new release')
    shutil.copyfile(src,dest);info=dict(**choices[key],checkpoint=key,weights_sha256=sha(src),training='runs/ready2-fit-kit/training.json' if key.startswith('k') else 'runs/ready2-fit/training.json',policy='75% entire clean validation +25% +12dB validation exact F1, averaged across auto and named family',optional_timing='quick / balanced(default) / confirm')
    cf.write_text(json.dumps(info,indent=1)+'\n')
    (ROOT/'research/ready2/SELECTION.json').write_text(json.dumps(dict(winner=key,candidates=choices),indent=1)+'\n')
    files=[dest,cf,DATA/'snapshot.json',DATA/'source_hashes.json',DATA/'audit.jsonl',DATA/'manifest.csv',DATA/'panel.json',ROOT/'research/ready2/PROTOCOL.md',ROOT/'research/ready2/SELECTION.json',ROOT/'stage.sh',ROOT/'bs2/score.py',ROOT/'scripts/evaluate.py',*sorted((ROOT/'readyline').glob('*.py')),*sorted((ROOT/'scripts/ready').glob('*.py'))]
    (ROOT/'ready2-release.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT)}\n' for p in files))
    print('Frozen',key,choices[key])
if __name__=='__main__':main()
