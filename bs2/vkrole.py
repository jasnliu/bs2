"""Optional narrow Vulkan experiment: one fixed 74x63 acoustic-candidate frame per dispatch.
Refuses software devices and general graphics queues; no silent CPU fallback; process-scoped driver.
"""
import ctypes as C
from pathlib import Path
import numpy as np
F=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
class Vulkan:
 def __init__(self,w):
  p=Path(__file__).resolve().parents[1]/'build'
  self.n=3 if isinstance(w,list) else 1
  d=self.d=C.CDLL(str(p/('libbs2triple.so' if self.n==3 else 'libbs2role.so')));d.vk_start.argtypes=[C.c_char_p];d.vk_name.restype=d.vk_error.restype=C.c_char_p;d.vk_finish.restype=None
  d.infer.argtypes=[F,F];d.set_weights.argtypes=[F,C.c_uint32];d.vk_dispatches.restype=C.c_ulonglong
  if d.vk_start(str(p).encode()):raise RuntimeError(d.vk_error().decode())
  ww=np.concatenate([m[k].ravel() for m in (w if self.n==3 else [w]) for k in ('mean','std','A','a','B','b','C','c')]).astype('f')
  if d.set_weights(ww,len(ww)):raise RuntimeError('incompatible model')
 def __call__(self,x):
  if x.shape!=(74,63):raise ValueError(x.shape)
  dst=np.empty((3,74,6) if self.n==3 else (74,6),'f')
  if self.d.infer(np.ascontiguousarray(x,dtype='f'),dst):raise RuntimeError(self.d.vk_error().decode())
  return dst
 def close(self):self.d.vk_finish()
