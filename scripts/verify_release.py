"""A fresh-audio/machine integrity check; does not open microphones or MIDI routing."""
from pathlib import Path
import hashlib,sys
base=Path(__file__).resolve().parents[1]
def verify():
 rows=(base/'release.sha256').read_text().splitlines()
 for row in rows:
  h,f=row.split('  ',1)
  with (base/f).open('rb') as fp:
   if hashlib.file_digest(fp,'sha256').hexdigest()!=h:raise ValueError(f'changed since freeze: {f}')
 print('Verified',len(rows),'frozen engine, scoring and model files')
if __name__=='__main__':verify()
