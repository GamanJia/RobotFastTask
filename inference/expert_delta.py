"""Lossless host encoding of differences between two BF16 parameter arrays."""
import numpy as np
import torch


def stage_expert_delta(weights, device):
    return {key:tuple(t.to(device=device,non_blocking=True) for t in packed)
            for key,packed in weights.items()}


def pack_delta(long_weight, short_weight):
    if long_weight.dtype != torch.bfloat16 or short_weight.dtype != torch.bfloat16:
        raise ValueError("expert delta requires BF16 tensors")
    a=long_weight.contiguous().view(torch.int16).numpy().reshape(-1)
    b=short_weight.contiguous().view(torch.int16).numpy().reshape(-1)
    if long_weight.shape != short_weight.shape or a.size >= 2**31:
        raise ValueError("incompatible expert parameter shapes")
    delta=np.subtract(b,a,dtype=np.int16)
    code=(delta & 15).astype(np.uint8)
    packed=code[::2].copy()
    packed[:len(code)//2] |= code[1::2]<<4
    indices=np.flatnonzero((delta < -8)|(delta > 7)).astype(np.int32)
    low=((code[indices].astype(np.int16)+8) % 16)-8
    residual=np.subtract(delta[indices],low,dtype=np.int16)
    return tuple(torch.from_numpy(array) for array in (packed,indices,residual))
