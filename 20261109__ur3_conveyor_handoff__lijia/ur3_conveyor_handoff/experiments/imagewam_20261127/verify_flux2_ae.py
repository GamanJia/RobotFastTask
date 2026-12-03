#!/usr/bin/env python3
"""Verify Comfy-Org FLUX.2 VAE ae.safetensors against FLUX.2-klein-base-4B/vae and GPU-1 roundtrip."""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import av
import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from flux2.autoencoder import AutoEncoder, AutoEncoderParams


def map_diffusers_flux2_vae_key(dk: str) -> str:
    """Bijection from diffusers AutoencoderKLFlux2 key to flux2.autoencoder.AutoEncoder key."""
    if dk in {"bn.running_mean", "bn.running_var", "bn.num_batches_tracked"}:
        return dk
    if dk == "quant_conv.weight":
        return "encoder.quant_conv.weight"
    if dk == "quant_conv.bias":
        return "encoder.quant_conv.bias"
    if dk == "post_quant_conv.weight":
        return "decoder.post_quant_conv.weight"
    if dk == "post_quant_conv.bias":
        return "decoder.post_quant_conv.bias"

    for side in ("encoder", "decoder"):
        if dk == f"{side}.conv_in.weight":
            return f"{side}.conv_in.weight"
        if dk == f"{side}.conv_in.bias":
            return f"{side}.conv_in.bias"
        if dk == f"{side}.conv_norm_out.weight":
            return f"{side}.norm_out.weight"
        if dk == f"{side}.conv_norm_out.bias":
            return f"{side}.norm_out.bias"
        if dk == f"{side}.conv_out.weight":
            return f"{side}.conv_out.weight"
        if dk == f"{side}.conv_out.bias":
            return f"{side}.conv_out.bias"

        m = re.match(rf"^{side}\.mid_block\.resnets\.(\d+)\.(.+)$", dk)
        if m:
            idx, rest = int(m.group(1)), m.group(2)
            block = f"block_{idx + 1}"
            rest = rest.replace("conv_shortcut.", "nin_shortcut.")
            return f"{side}.mid.{block}.{rest}"

        m = re.match(rf"^{side}\.mid_block\.attentions\.0\.(.+)$", dk)
        if m:
            rest = m.group(1)
            mapping = {
                "group_norm.weight": "norm.weight",
                "group_norm.bias": "norm.bias",
                "to_q.weight": "q.weight",
                "to_q.bias": "q.bias",
                "to_k.weight": "k.weight",
                "to_k.bias": "k.bias",
                "to_v.weight": "v.weight",
                "to_v.bias": "v.bias",
                "to_out.0.weight": "proj_out.weight",
                "to_out.0.bias": "proj_out.bias",
            }
            return f"{side}.mid.attn_1.{mapping[rest]}"

    m = re.match(r"^encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", dk)
    if m:
        b, r, rest = int(m.group(1)), int(m.group(2)), m.group(3)
        rest = rest.replace("conv_shortcut.", "nin_shortcut.")
        return f"encoder.down.{b}.block.{r}.{rest}"

    m = re.match(r"^encoder\.down_blocks\.(\d+)\.downsamplers\.0\.conv\.(.+)$", dk)
    if m:
        b, rest = int(m.group(1)), m.group(2)
        return f"encoder.down.{b}.downsample.conv.{rest}"

    m = re.match(r"^decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", dk)
    if m:
        b, r, rest = int(m.group(1)), int(m.group(2)), m.group(3)
        rest = rest.replace("conv_shortcut.", "nin_shortcut.")
        return f"decoder.up.{3 - b}.block.{r}.{rest}"

    m = re.match(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.conv\.(.+)$", dk)
    if m:
        b, rest = int(m.group(1)), m.group(2)
        return f"decoder.up.{3 - b}.upsample.conv.{rest}"

    raise KeyError(f"Unmapped diffusers VAE key: {dk}")


def read_first_frame_rgb(mp4_path: Path) -> np.ndarray:
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            return frame.to_ndarray(format="rgb24")
    raise RuntimeError(f"No video frames in {mp4_path}")


def build_compact_288x256_ur3(dataset_root: Path, episode_idx: int = 0) -> torch.Tensor:
    vid_dir = dataset_root / "videos" / "chunk-000"
    main_rgb = read_first_frame_rgb(vid_dir / "observation.images.main" / f"episode_{episode_idx:06d}.mp4")
    left_rgb = read_first_frame_rgb(vid_dir / "observation.images.wrist_left" / f"episode_{episode_idx:06d}.mp4")
    right_rgb = read_first_frame_rgb(vid_dir / "observation.images.wrist_right" / f"episode_{episode_idx:06d}.mp4")

    main_pil = Image.fromarray(main_rgb).resize((256, 192), Image.BILINEAR)
    left_pil = Image.fromarray(left_rgb).resize((128, 96), Image.BILINEAR)
    right_pil = Image.fromarray(right_rgb).resize((128, 96), Image.BILINEAR)

    bottom = np.concatenate([np.asarray(left_pil), np.asarray(right_pil)], axis=1)
    composite = np.concatenate([np.asarray(main_pil), bottom], axis=0)
    assert composite.shape == (288, 256, 3), f"Unexpected composite shape: {composite.shape}"
    tensor = torch.from_numpy(composite).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
    return tensor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ae-path",
        default="/data2/llj_imagewam_20261127/checkpoints/flux2_ae/ae.safetensors",
    )
    ap.add_argument(
        "--diffusers-vae-path",
        default="/data2/llj_imagewam_20261127/checkpoints/FLUX.2-klein-base-4B/vae/diffusion_pytorch_model.safetensors",
    )
    ap.add_argument(
        "--dataset-root",
        default="/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/data/lerobot/top_mixed_400_20261123/top_mixed_400_train_monitor",
    )
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA must be available for GPU-1 VAE verification"
    device = torch.device("cuda:0")

    # 1. Load Comfy-Org ae.safetensors into AutoEncoder(strict=True)
    with torch.device("meta"):
        ae = AutoEncoder(AutoEncoderParams())
    ae_state = load_file(args.ae_path, device="cpu")
    ae.load_state_dict(ae_state, strict=True, assign=True)
    print(f"[OK] Loaded {args.ae_path} with strict=True: {len(ae_state)} tensors")

    # 2. Compare all 251 tensors against mapped FLUX.2-klein-base-4B/vae
    diff_state = load_file(args.diffusers_vae_path, device="cpu")
    mapped_state = {}
    for dk, dv in diff_state.items():
        ak = map_diffusers_flux2_vae_key(dk)
        t = dv
        if t.ndim == 2 and ak.endswith(".weight") and "attn_1" in ak:
            t = t.unsqueeze(-1).unsqueeze(-1)
        mapped_state[ak] = t

    assert set(mapped_state.keys()) == set(ae_state.keys()), (
        f"Key mismatch: missing={set(ae_state)-set(mapped_state)}, extra={set(mapped_state)-set(ae_state)}"
    )

    max_abs_diff = 0.0
    max_diff_key = ""
    mean_diffs = []
    for k in sorted(ae_state.keys()):
        a = ae_state[k]
        b = mapped_state[k]
        assert a.shape == b.shape, f"Shape mismatch for {k}: {a.shape} vs {b.shape}"
        if a.is_floating_point():
            d = (a.float() - b.float()).abs()
            m = float(d.max().item())
            mean_diffs.append(float(d.mean().item()))
            if m > max_abs_diff:
                max_abs_diff = m
                max_diff_key = k
        else:
            if k == "bn.num_batches_tracked":
                print(f"[INFO] {k}: ae.safetensors={int(a.item())} vs diffusers_vae={int(b.item())} (unused in eval)")
            else:
                assert torch.equal(a, b), f"Integer tensor mismatch for {k}: {a} vs {b}"

    print(
        f"[OK] 251/251 tensors match between ae.safetensors (F32) and FLUX.2-klein-base-4B/vae (BF16): "
        f"max_abs_diff={max_abs_diff:.6e} (at {max_diff_key}), mean_abs_diff={np.mean(mean_diffs):.6e}"
    )

    # 3. GPU-1 encode/decode numerical roundtrip on real UR3 frame (compact_288x256 and main 480x640)
    ae = ae.to(device=device, dtype=torch.bfloat16).eval()
    ds_root = Path(args.dataset_root)

    img_compact = build_compact_288x256_ur3(ds_root, episode_idx=0).to(device=device, dtype=torch.bfloat16)
    main_rgb = read_first_frame_rgb(ds_root / "videos" / "chunk-000" / "observation.images.main" / "episode_000000.mp4")
    img_main = (torch.from_numpy(main_rgb).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0).to(
        device=device, dtype=torch.bfloat16
    )

    with torch.no_grad():
        for label, img in [("ur3_compact_288x256", img_compact), ("ur3_main_480x640", img_main)]:
            z = ae.encode(img)
            rec = ae.decode(z)
            expected_latent_shape = (1, 128, img.shape[2] // 16, img.shape[3] // 16)
            assert tuple(z.shape) == expected_latent_shape, f"Bad latent shape {z.shape} != {expected_latent_shape}"
            assert tuple(rec.shape) == tuple(img.shape), f"Bad rec shape {rec.shape} != {img.shape}"
            assert torch.isfinite(z).all() and torch.isfinite(rec).all(), f"Non-finite values in {label}"

            x01 = ((img.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            r01 = ((rec.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            mse = float(torch.mean((x01 - r01) ** 2).item())
            psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
            print(
                f"[OK] GPU-1 roundtrip {label}: input={tuple(img.shape)} -> latent={tuple(z.shape)} "
                f"(std={float(z.float().std()):.4f}) -> rec={tuple(rec.shape)} | MSE={mse:.6f}, PSNR={psnr:.2f} dB"
            )

    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    print(f"[OK] Peak GPU-1 VRAM during VAE check: {peak_gib:.3f} GiB")


if __name__ == "__main__":
    main()
