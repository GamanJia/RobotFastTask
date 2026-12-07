"""Apply host-staged nibble deltas directly to the bit representation on the GPU."""
import torch
import triton
import triton.language as tl


@triton.jit
def _add_nibbles(dst, packed, n, SIGN:tl.constexpr, BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    bits=tl.load(packed+i//2,mask=i<n,other=0).to(tl.int32)
    code=(bits >> (4*(i%2))) & 15
    delta=tl.where(code<8,code,code-16)
    old=tl.load(dst+i,mask=i<n,other=0).to(tl.int32)
    tl.store(dst+i,(old+SIGN*delta).to(tl.int16),mask=i<n)


@triton.jit
def _add_residual(dst, indices, residual, n, SIGN:tl.constexpr, BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    at=tl.load(indices+i,mask=i<n,other=0)
    delta=tl.load(residual+i,mask=i<n,other=0).to(tl.int32)
    old=tl.load(dst+at,mask=i<n,other=0).to(tl.int32)
    tl.store(dst+at,(old+SIGN*delta).to(tl.int16),mask=i<n)


def apply_delta(dst, host_delta, sign):
    bits=dst.detach().view(torch.int16)
    packed,indices,residual=(x.to(device=dst.device,non_blocking=True) for x in host_delta)
    _add_nibbles[(triton.cdiv(dst.numel(),512),)](bits,packed,dst.numel(),sign,512)
    if indices.numel():
        _add_residual[(triton.cdiv(indices.numel(),256),)](bits,indices,residual,indices.numel(),sign,256)
