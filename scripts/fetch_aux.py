"""Fetch only the public supplemental assets used locally. Refuse to overwrite other bytes."""
from pathlib import Path
import argparse,hashlib,os,urllib.request
ROOT=Path(__file__).resolve().parents[1]/'data';Z='https://zenodo.org/records/'
drum='Drum_beat.ogg';h=hashlib.md5(drum.encode()).hexdigest()
assets={'guitar':[
 ('annotation.zip',Z+'3371780/files/annotation.zip','md5','b39b78e63d3446f2e54ddb7a54df9b10'),
 ('audio_mono-mic.zip',Z+'3371780/files/audio_mono-mic.zip','md5','275966d6610ac34999b58426beb119c3'),
 (drum,f'https://upload.wikimedia.org/wikipedia/commons/{h[:1]}/{h[:2]}/'+drum,'sha1','2128861dbdcdf7829ee4865127758f119c6abe6c')],
 'bass':[('single-tracks.zip',Z+'7544099/files/IDMT-SMT-BASS-SINGLE-TRACKS.zip','md5','c85540c664e8b13badd86880bacf11fa')],
 'train':[('TinySOL.tar.gz',Z+'3685367/files/TinySOL.tar.gz','md5','36030a7fe389da86c3419e5ee48e3b7f')]}
meta=ROOT/'train/raw/TinySOL_metadata.csv'
assets['train'].append(('TinySOL_metadata.csv',Z+'3685367/files/TinySOL_metadata.csv','sha256','925727f1036cb3d574856470be6b04af5c9961102902a23cc8eafc7907d040da'))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('sets',nargs='+',choices=assets);o=ap.parse_args()
 for group in o.sets:
  for name,url,alg,expected in assets[group]:
   dst=ROOT/group/'raw'/name;dst.parent.mkdir(exist_ok=True,parents=True);tmp=dst.with_suffix(dst.suffix+'.part')
   path=dst
   if not dst.exists():
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'bs2 local research/1.0'}),timeout=120) as inp,tmp.open('xb') as out:
     while b:=inp.read(1<<20):out.write(b)
    path=tmp
   with path.open('rb') as f:
    if hashlib.file_digest(f,alg).hexdigest()!=expected:raise ValueError(f'checksum {path}, refusing to overwrite')
   if path==tmp:os.replace(tmp,dst)
   print('verified',dst)
if __name__=='__main__':main()
