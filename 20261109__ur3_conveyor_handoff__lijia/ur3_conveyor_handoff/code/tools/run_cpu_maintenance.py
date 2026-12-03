"""Run local file-transfer/analysis maintenance on the permitted CPU/memory node."""
import ctypes
import os
import sys

if len(sys.argv) < 2:
    raise SystemExit('Provide one explicit maintenance command')
os.sched_setaffinity(0, {32, 33})
mask = ctypes.c_ulong(2)
if ctypes.CDLL('libnuma.so.1').set_mempolicy(2, ctypes.byref(mask), 64) != 0:
    raise RuntimeError('Cannot bind local maintenance allocations to NUMA1')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '2'
os.execvpe(sys.argv[1], sys.argv[1:], os.environ)
