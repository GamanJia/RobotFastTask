#!/usr/bin/env python3
"""GPU-1 post-step inference dry-run smoke test for ImageWAM FLUX.2-4B on UR3."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import av
from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import pyarrow.parquet as pq
import torch

from imagewam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from imagewam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from imagewam.models.backbones.flux2_imports import ensure_flux2_importable
from imagewam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()


def read_first_frame_rgb(mp4_path: Path) -> np.ndarray:
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            return frame.to_ndarray(format="rgb24")
    raise RuntimeError(f"No video frames in {mp4_path}")


def build_compact_288x256(dataset_root: Path, episode_idx: int = 0) -> np.ndarray:
    vid_dir = dataset_root / "videos" / "chunk-000"
    main_rgb = read_first_frame_rgb(vid_dir / "observation.images.main" / f"episode_{episode_idx:06d}.mp4")
    left_rgb = read_first_frame_rgb(vid_dir / "observation.images.wrist_left" / f"episode_{episode_idx:06d}.mp4")
    right_rgb = read_first_frame_rgb(vid_dir / "observation.images.wrist_right" / f"episode_{episode_idx:06d}.mp4")

    main_pil = Image.fromarray(main_rgb).resize((256, 192), Image.BILINEAR)
    left_pil = Image.fromarray(left_rgb).resize((128, 96), Image.BILINEAR)
    right_pil = Image.fromarray(right_rgb).resize((128, 96), Image.BILINEAR)
    bottom = np.concatenate([np.asarray(left_pil), np.asarray(right_pil)], axis=1)
    composite = np.concatenate([np.asarray(main_pil), bottom], axis=0)
    assert composite.shape == (288, 256, 3)
    return composite


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-dir",
        default="/data2/llj_imagewam_20261127/runs/smoke_train",
    )
    ap.add_argument(
        "--checkpoint",
        default=None,
    )
    ap.add_argument(
        "--val-root",
        default="/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/data/lerobot/top_mixed_400_20261123/top_mixed_400_train_monitor",
    )
    ap.add_argument("--num-inference-steps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-vram-gib", type=float, default=42.0)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA must be available"
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)

    run_dir = Path(args.run_dir)
    cfg = OmegaConf.load(run_dir / "config.yaml")
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (run_dir / "checkpoints" / "weights" / "step_000005.pt")
    stats_path = run_dir / "dataset_stats.json"
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"
    assert stats_path.is_file(), f"Missing stats json: {stats_path}"

    ensure_flux2_importable(str(cfg.model.flux2_src_path))
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    model_cfg.load_text_encoder = False
    if "flux2_lora_config" in model_cfg and bool(model_cfg.flux2_lora_config.get("save_lora_merged", False)):
        model_cfg.flux2_lora_config.enabled = False
    model = instantiate(model_cfg, model_dtype=torch.bfloat16, device=str(device))
    model.load_checkpoint(str(ckpt_path))
    model = model.to(device).eval()

    processor = instantiate(cfg.data.val.processor).eval()
    dataset_stats = load_dataset_stats_from_json(str(stats_path))
    processor.set_normalizer_from_stats(dataset_stats)

    val_root = Path(args.val_root)
    ep_pq = pq.read_table(val_root / "data" / "chunk-000" / "episode_000000.parquet")
    state_0 = np.asarray(ep_pq["observation.state"][0].as_py(), dtype=np.float32)
    assert state_0.shape == (14,)

    state_batch = {"state": {"default": torch.from_numpy(state_0).unsqueeze(0)}}
    state_batch = processor.action_state_transform(state_batch)
    state_batch = processor.normalizer.forward(state_batch)
    proprio = state_batch["state"]["default"]  # [1, 14]

    composite = build_compact_288x256(val_root, episode_idx=0)
    image_tensor = (
        torch.from_numpy(composite)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=torch.bfloat16)
        * (2.0 / 255.0)
        - 1.0
    )

    task_rec = json.loads((val_root / "meta" / "tasks.jsonl").read_text().splitlines()[0])
    prompt = DEFAULT_PROMPT.format(task=task_rec["task"])
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    cache_dir = Path(str(cfg.data.val.qwen_text_cache_dir))
    qwen_ctx_len = int(cfg.data.val.qwen_context_len)
    cache_file = cache_dir / f"{prompt_hash}.qwen3_flux2_len{qwen_ctx_len}.pt"
    assert cache_file.is_file(), f"Missing Qwen3 text cache: {cache_file}"
    cache_payload = torch.load(cache_file, map_location="cpu")
    context = cache_payload["text_hidden_states"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    context_mask = cache_payload["text_attention_mask"].unsqueeze(0).to(device=device)

    action_horizon = int(cfg.data.val.num_frames) - 1
    with torch.no_grad():
        pred = model.infer_action(
            prompt=None,
            input_image=image_tensor,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed,
            rand_device="cpu",
        )

    raw_action = pred["action"]
    assert tuple(raw_action.shape) == (action_horizon, 14), f"Unexpected raw shape: {raw_action.shape}"
    denorm_action = (
        processor.normalizer.normalizers["action"]["default"]
        .backward(raw_action.unsqueeze(0).to(dtype=torch.float32, device="cpu"))[0]
        .numpy()
        .astype(np.float32)
    )
    assert denorm_action.shape == (action_horizon, 14)
    assert denorm_action.dtype == np.float32
    assert np.isfinite(denorm_action).all(), "Non-finite values in denorm_action"

    padded_50 = np.concatenate([denorm_action, np.repeat(denorm_action[-1:], 50 - action_horizon, axis=0)], axis=0)
    assert padded_50.shape == (50, 14) and padded_50.dtype == np.float32 and np.isfinite(padded_50).all()

    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert peak_gib <= args.max_vram_gib, f"Peak VRAM {peak_gib:.3f} GiB > {args.max_vram_gib} GiB"
    print(f"[OK] checkpoint={ckpt_path}")
    print(f"[OK] action_48: shape={denorm_action.shape}, dtype={denorm_action.dtype}, finite={np.isfinite(denorm_action).all()}")
    print(
        f"[OK] stats: min={float(denorm_action.min()):.5f}, max={float(denorm_action.max()):.5f}, "
        f"mean={float(denorm_action.mean()):.5f}, std={float(denorm_action.std()):.5f}"
    )
    print(f"[OK] padded_50: shape={padded_50.shape}, dtype={padded_50.dtype}, finite={np.isfinite(padded_50).all()}")
    print(f"[OK] Peak GPU-1 inference VRAM: {peak_gib:.3f} GiB (limit {args.max_vram_gib:.1f} GiB)")


if __name__ == "__main__":
    main()
