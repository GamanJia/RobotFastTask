#!/usr/bin/env python3
"""CPU-only checkpoint soup utility for ImageWAM lora_merged .pt checkpoints."""
from __future__ import annotations

import argparse
from pathlib import Path
import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpts", nargs="+", required=True, type=Path)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    n = len(args.ckpts)
    ws = args.weights if args.weights is not None else [1.0 / n] * n
    assert len(ws) == n, "Length of --weights must match --ckpts"
    wsum = sum(ws)
    ws = [w / wsum for w in ws]

    print(f"Building checkpoint soup from {n} checkpoints with weights={[round(w, 4) for w in ws]}...")
    base = torch.load(str(args.ckpts[0]), map_location="cpu", weights_only=False)
    acc_mot = {k: v.float() * ws[0] for k, v in base["mot"].items()}
    acc_prop = {k: v.float() * ws[0] for k, v in base.get("proprio_encoder", {}).items()}
    dtypes_mot = {k: v.dtype for k, v in base["mot"].items()}
    dtypes_prop = {k: v.dtype for k, v in base.get("proprio_encoder", {}).items()}

    for ckpt_path, w in zip(args.ckpts[1:], ws[1:]):
        cur = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        for k, v in cur["mot"].items():
            acc_mot[k].add_(v.float(), alpha=w)
        for k, v in cur.get("proprio_encoder", {}).items():
            acc_prop[k].add_(v.float(), alpha=w)
        del cur

    out_payload = {
        "mot": {k: v.to(dtype=dtypes_mot[k]) for k, v in acc_mot.items()},
        "step": base.get("step", 0),
        "torch_dtype": base.get("torch_dtype", "torch.bfloat16"),
        "checkpoint_format": base.get("checkpoint_format", "lora_merged"),
        "save_trainable_only": False,
        "soup_sources": [str(p) for p in args.ckpts],
        "soup_weights": ws,
    }
    if acc_prop:
        out_payload["proprio_encoder"] = {k: v.to(dtype=dtypes_prop[k]) for k, v in acc_prop.items()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, str(args.out))
    print(f"[OK] Saved soup checkpoint: {args.out} ({args.out.stat().st_size / 1e9:.3f} GB)")


if __name__ == "__main__":
    main()
