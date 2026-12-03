#!/usr/bin/env python3
"""Clean, GPU-1 / NUMA0-pinned BF16 ImageWAM (FLUX.2-4B MoT) policy server for UR3 closed-loop eval.

Speaks the exact AF_UNIX multiprocessing.connection protocol (authkey=b"ur3-local-policy")
used by `ur3_cas_executor.py` / `eval_p0.py`, returning (50, 14) float32 joint+gripper actions.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[2]
IMAGEWAM_SRC = ROOT / "third_party/ImageWAM/src"
FLUX2_SRC = ROOT / "third_party/flux2/src"
for p in (str(IMAGEWAM_SRC), str(FLUX2_SRC), str(ROOT / "third_party/flux2")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hydra.utils import instantiate
from omegaconf import OmegaConf

from imagewam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from imagewam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from imagewam.models.backbones.flux2_imports import ensure_flux2_importable
from imagewam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()

BASE_PROMPT = "flatten the garment on the conveyor"


def bind_numa(node: int = 0) -> bool:
    try:
        numa = ctypes.CDLL("libnuma.so.1", use_errno=True)
        mask = ctypes.c_ulong(1 << int(node))
        if numa.set_mempolicy(2, ctypes.byref(mask), 64) == 0:
            return True
    except OSError:
        pass
    return False


def build_compact_288x256_tensor(
    main_rgb: np.ndarray,
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Match RobotVideoDataset compact_288x256 preprocessing bit-for-bit."""
    def _prep(arr: np.ndarray, size: list[int]) -> torch.Tensor:
        # [H, W, 3] uint8 -> [1, 3, H, W] float32 in [0, 1]
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).to(
            device=device, dtype=torch.float32
        ) / 255.0
        # val_transforms first resizes to [240, 320] if not already [240, 320]
        if t.shape[-2:] != (240, 320):
            t = TF.resize(t, size=[240, 320], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
        return TF.resize(t, size=size, interpolation=TF.InterpolationMode.BILINEAR, antialias=True)

    cam_top = _prep(main_rgb, [192, 256])
    cam_left = _prep(left_rgb, [96, 128])
    cam_right = _prep(right_rgb, [96, 128])
    bottom = torch.cat([cam_left, cam_right], dim=-1)     # [1, 3, 96, 256]
    comp = torch.cat([cam_top, bottom], dim=-2)           # [1, 3, 288, 256]
    # Normalize(mean=0.5, std=0.5) -> [-1, 1]
    return (comp * 2.0 - 1.0).to(dtype=dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Training run dir containing config.yaml & dataset_stats.json")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to step_XXXXXX.pt weights checkpoint")
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--num-steps", type=int, default=5, help="ODE denoising steps for action inference")
    parser.add_argument("--action-horizon", type=int, default=None, help="Override action horizon (default: cfg num_frames - 1)")
    parser.add_argument("--consensus-k", type=int, default=1, help="Parallel ODE draws (>1 uses KV-cached batched ActionDiT + consensus aggregation)")
    parser.add_argument("--consensus-mode", type=str, choices=("medoid", "medoid24", "cluster3"), default="medoid",
                        help="Aggregation over K draws: medoid ([:15] arm joints), medoid24 ([:24] all 14D), cluster3 (3-NN arm mean + medoid grippers)")
    parser.add_argument("--expected-prompt", type=str, default=BASE_PROMPT)
    parser.add_argument("--numa-node", type=int, choices=(0, 1), default=0)
    parser.add_argument("--approach-model", type=Path, help="Optional E15 visual left-grasp feedback weights")
    parser.add_argument("--grasp-ranker", type=Path, help="Optional contact-target model for three sampled grasp plans")
    parser.add_argument("--grasp-geometry", type=Path)
    parser.add_argument("--pad-scorer", type=Path)
    parser.add_argument("--right-pad-scorer", type=Path)
    args = parser.parse_args()
    ranker = None
    if args.grasp_ranker is not None:
        if args.grasp_geometry is None or args.consensus_k != 1:
            parser.error("--grasp-ranker requires --grasp-geometry and consensus-k=1")
        sys.path.insert(0, str(ROOT/"experiments/cloth_coverage_20261201"))
        from grasp_proposal_ranker import GraspRanker
        ranker = GraspRanker(args.grasp_ranker,args.grasp_geometry,args.pad_scorer,args.right_pad_scorer)
    approach = None
    if args.approach_model is not None:
        from approach_feedback import ApproachModel
        approach = ApproachModel(args.approach_model)

    bound = bind_numa(args.numa_node)
    assert torch.cuda.is_available(), "CUDA must be available"
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.perf_counter()
    cfg = OmegaConf.load(args.run_dir / "config.yaml")
    history_frames = int(cfg.data.val.get("history_frames", 0))
    if history_frames and (ranker is not None or args.consensus_k != 1):
        raise ValueError("Historical images require single-sample FLUX.2 inference")
    stats_path = args.run_dir / "dataset_stats.json"
    assert args.checkpoint.is_file(), f"Missing checkpoint: {args.checkpoint}"
    assert stats_path.is_file(), f"Missing dataset_stats.json: {stats_path}"

    ensure_flux2_importable(str(cfg.model.flux2_src_path))
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    model_cfg.load_text_encoder = False
    # At inference, load merged plain linear weights directly if checkpoint was lora_merged
    # Keeping lora disabled avoids redundant LoRA wrappers when checkpoint is lora_merged!
    ckpt_peek = torch.load(str(args.checkpoint), map_location="cpu", mmap=True, weights_only=False)
    is_lora_merged = str(ckpt_peek.get("checkpoint_format", "")) == "lora_merged"
    del ckpt_peek
    if is_lora_merged and "flux2_lora_config" in model_cfg:
        model_cfg.flux2_lora_config.enabled = False

    model = instantiate(model_cfg, model_dtype=torch.bfloat16, device=str(device))
    model.load_checkpoint(str(args.checkpoint))
    model = model.to(device).eval()

    processor = instantiate(cfg.data.val.processor).eval()
    dataset_stats = load_dataset_stats_from_json(str(stats_path))
    processor.set_normalizer_from_stats(dataset_stats)

    # Load precomputed Qwen3 text embedding once onto GPU (0 GiB Qwen3 VRAM!)
    full_prompt = DEFAULT_PROMPT.format(task=BASE_PROMPT)
    prompt_hash = hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()
    cache_dir = Path(str(cfg.data.val.qwen_text_cache_dir))
    qwen_ctx_len = int(cfg.data.val.qwen_context_len)
    cache_file = cache_dir / f"{prompt_hash}.qwen3_flux2_len{qwen_ctx_len}.pt"
    assert cache_file.is_file(), f"Missing Qwen3 text cache: {cache_file}"
    cache_payload = torch.load(cache_file, map_location="cpu", weights_only=False)
    context = cache_payload["text_hidden_states"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    context_mask = cache_payload["text_attention_mask"].unsqueeze(0).to(device=device)

    action_horizon = int(args.action_horizon) if args.action_horizon is not None else (int(cfg.data.val.num_frames) - 1)
    action_norm = processor.normalizer.normalizers["action"]["default"]
    j_idx = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.int64)

    def _expand_kv_batch(obj, k_batch: int):
        if torch.is_tensor(obj):
            return obj.expand(k_batch, *obj.shape[1:]) if obj.shape[0] == 1 else obj
        if isinstance(obj, dict):
            return {kk: _expand_kv_batch(vv, k_batch) for kk, vv in obj.items()}
        if isinstance(obj, list):
            return [_expand_kv_batch(vv, k_batch) for vv in obj]
        if isinstance(obj, tuple):
            return tuple(_expand_kv_batch(vv, k_batch) for vv in obj)
        return obj

    @torch.no_grad()
    def infer_flux2_multi_k(
        input_image: torch.Tensor,
        proprio_t: torch.Tensor,
        k_batch: int,
        base_seed: int,
        steps: int,
    ) -> torch.Tensor:
        """Compute 4B FLUX.2 video KV-cache ONCE and denoise K action trajectories in parallel."""
        text_hidden, text_mask = model._prepare_flux2_infer_text(None, context, context_mask)
        if model.proprio_encoder is not None or proprio_t is not None:
            text_hidden, text_mask = model._append_proprio_to_context_if_enabled(
                context=text_hidden,
                context_mask=text_mask,
                proprio=proprio_t,
                source="FLUX.2 batched consensus inference",
            )
        ref_tokens, ref_img_ids = model._encode_flux2_image_tokens(input_image, time_value=10.0)
        empty_target = ref_tokens.new_zeros(1, 0, ref_tokens.shape[-1])
        empty_target_ids = ref_img_ids.new_zeros(1, 0, ref_img_ids.shape[-1])
        video_timestep = torch.zeros((1,), dtype=ref_tokens.dtype, device=device)
        video_pre = model.video_expert.pre_dit(
            x=empty_target,
            timestep=video_timestep,
            context=text_hidden,
            context_mask=text_mask,
            ref_image_hidden_states=ref_tokens,
            target_img_ids=empty_target_ids,
            ref_img_ids=ref_img_ids,
        )
        prefix_mask = model._build_mot_attention_mask_flux2(
            batch_size=1,
            txt_len=int(video_pre["txt_len"]),
            target_len=0,
            cond_len=int(video_pre["cond_len"]),
            action_len=0,
            device=device,
            text_attention_mask=video_pre["text_mask"],
        )
        video_kv = model.mot.prefill_flux2_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            attention_mask=prefix_mask,
        )
        kv_k = _expand_kv_batch(video_kv, k_batch)
        tm_k = video_pre["text_mask"].expand(k_batch, -1) if video_pre["text_mask"] is not None else None
        full_mask = model._build_mot_attention_mask_flux2(
            batch_size=k_batch,
            txt_len=int(video_pre["txt_len"]),
            target_len=0,
            cond_len=int(video_pre["cond_len"]),
            action_len=action_horizon,
            device=device,
            text_attention_mask=tm_k,
        )
        prefix_len = int(video_pre["txt_len"]) + int(video_pre["cond_len"])
        lat = torch.cat(
            [
                torch.randn(
                    (1, action_horizon, model.action_expert.action_dim),
                    generator=torch.Generator(device="cpu").manual_seed((base_seed + k * 7919) & 0x7FFFFFFF),
                    device="cpu",
                    dtype=torch.float32,
                )
                for k in range(k_batch)
            ],
            dim=0,
        ).to(device=device, dtype=torch.bfloat16)
        infer_ts, infer_ds = model.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=steps,
            device=device,
            dtype=lat.dtype,
        )
        for st_a, sd_a in zip(infer_ts, infer_ds):
            t_a = st_a.expand(k_batch).to(dtype=lat.dtype, device=device)
            ap = model.action_expert.pre_dit(
                action_tokens=lat,
                timestep=model._scheduler_timestep_to_unit(t_a, model.infer_action_scheduler),
            )
            at = model.mot.forward_action_with_video_cache(
                action_tokens=ap["tokens"],
                action_freqs=None,
                action_t_mod=ap["t_mod"],
                action_context_payload={"ids": ap["ids"]},
                video_kv_cache=kv_k,
                attention_mask=full_mask,
                video_seq_len=prefix_len,
            )
            pa = model.action_expert.post_dit(at, ap)
            lat = model.infer_action_scheduler.step(pa, sd_a, lat)
        return lat.detach().to(device="cpu", dtype=torch.float32)

    @torch.no_grad()
    def infer_one(obs: dict) -> np.ndarray:
        state_np = np.asarray(obs["state"], dtype=np.float32)
        state_batch = {"state": {"default": torch.from_numpy(state_np).unsqueeze(0)}}
        state_batch = processor.action_state_transform(state_batch)
        state_batch = processor.normalizer.forward(state_batch)
        proprio = state_batch["state"]["default"]  # [1, 14]

        img = build_compact_288x256_tensor(
            obs["main"], obs["wrist_left"], obs["wrist_right"], device=device, dtype=torch.bfloat16
        )

        history = {}
        if history_frames:
            previous = obs.get("_previous_views")
            if previous is None:
                if obs.get("_frame_index", 0) != 0:
                    raise ValueError("The history policy requires the previous query views")
                previous = obs
            history["previous_image"] = build_compact_288x256_tensor(
                previous["main"], previous["wrist_left"], previous["wrist_right"], device=device, dtype=torch.bfloat16)
        noise = obs.get("_policy_noise")
        if noise is not None:
            base_seed = int(
                np.frombuffer(np.asarray(noise, dtype=np.float32)[:2, :2].tobytes(), dtype=np.uint32).sum()
            ) & 0x7FFFFFFF
        else:
            base_seed = 42

        rank_now = ranker is not None and ranker.active(obs.get("_frame_index"))
        K = 3 if rank_now else max(1, int(args.consensus_k))
        if K == 1:
            pred = model.infer_action(
                **history,
                prompt=None,
                input_image=img,
                action_horizon=action_horizon,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                num_inference_steps=int(args.num_steps),
                seed=base_seed,
                rand_device="cpu",
            )
            raw_act = pred["action"]  # [action_horizon, 14] CPU float32
            best = action_norm.backward(raw_act.unsqueeze(0))[0].numpy().astype(np.float32)
        else:
            raw_k = infer_flux2_multi_k(img, proprio, K, base_seed, int(args.num_steps))  # [K, H, 14]
            stack = action_norm.backward(raw_k).numpy().astype(np.float32)  # [K, H, 14]
            if rank_now:
                best = ranker.choose(stack, obs)
            elif args.consensus_mode == "medoid24":
                # Weighted normalized feature space across first 24 steps (0.8s) including grippers
                h_sel = min(24, action_horizon)
                feats = raw_k[:, :h_sel, :].numpy().reshape(K, -1)
                dmat = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=-1)
                best = stack[int(np.argmin(dmat.sum(axis=1)))]
            elif args.consensus_mode == "cluster3":
                # Pick geometric medoid on [:15] arm joints, average 3 closest draws on arm joints, keep crisp medoid grippers
                h_sel = min(15, action_horizon)
                feats = stack[:, :h_sel, :][:, :, j_idx].reshape(K, -1)
                dmat = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=-1)
                med = int(np.argmin(dmat.sum(axis=1)))
                nn = np.argsort(dmat[med])[: min(3, K)]
                best = stack[med].copy()
                best[:, j_idx] = stack[nn][:, :, j_idx].mean(axis=0)
            else:
                feats = stack[:, : min(15, action_horizon), :][:, :, j_idx].reshape(K, -1)
                dists = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=-1).sum(axis=1)
                best = stack[int(np.argmin(dists))]

        tick = obs.get("_frame_index")
        if approach is not None and tick in (10, 20, 30):
            best = approach.correct(best, int(tick), state_np, obs["main"], obs["wrist_left"])
        if action_horizon < 50:
            best = np.concatenate([best, np.repeat(best[-1:], 50 - action_horizon, axis=0)], axis=0)
        elif action_horizon > 50:
            best = best[:50]
        return np.ascontiguousarray(best, dtype=np.float32)

    # Warmup inference before writing ready.json
    dummy_obs = {
        "state": np.zeros((14,), dtype=np.float32),
        "main": np.zeros((480, 640, 3), dtype=np.uint8),
        "wrist_left": np.zeros((240, 320, 3), dtype=np.uint8),
        "wrist_right": np.zeros((240, 320, 3), dtype=np.uint8),
        "_policy_noise": np.zeros((50, 32), dtype=np.float32),
    }
    tw0 = time.perf_counter()
    warm_act = infer_one(dummy_obs)
    assert warm_act.shape == (50, 14) and np.isfinite(warm_act).all()
    warm_ms = (time.perf_counter() - tw0) * 1000.0
    tw1 = time.perf_counter()
    _ = infer_one(dummy_obs)
    steady_ms = (time.perf_counter() - tw1) * 1000.0
    ranked_ms = None
    if ranker is not None:
        ranked_obs = {**dummy_obs, "_frame_index": 20}
        infer_one(ranked_obs)
        start_ranked = time.perf_counter()
        ranked_action = infer_one(ranked_obs)
        assert ranked_action.shape == warm_act.shape and np.isfinite(ranked_action).all()
        ranked_ms = round((time.perf_counter() - start_ranked) * 1000., 1)
    load_s = time.perf_counter() - t0
    vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

    if args.socket.exists():
        args.socket.unlink()
    args.socket.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": "ImageWAM-FLUX.2-4B",
        "run_dir": str(args.run_dir.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "lora_merged": is_lora_merged,
        "action_horizon": action_horizon,
        "num_steps": int(args.num_steps),
        "approach_model": None if args.approach_model is None else str(args.approach_model),
        "consensus_k": int(args.consensus_k),
        "grasp_ranker": None if args.grasp_ranker is None else str(args.grasp_ranker),
        "ranked_infer_ms": ranked_ms,
        "history_frames": history_frames,
        "right_pad_scorer": None if args.right_pad_scorer is None else str(args.right_pad_scorer),
        "pad_scorer": None if args.pad_scorer is None else str(args.pad_scorer),
        "prompt": args.expected_prompt,
        "load_s": round(load_s, 2),
        "warmup_ms": round(warm_ms, 1),
        "steady_infer_ms": round(steady_ms, 1),
        "peak_vram_gib": round(vram_gib, 2),
        "numa0_bound": bound,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "stats_sha256": hashlib.sha256(stats_path.read_bytes()).hexdigest(),
    }

    with Listener(str(args.socket), family="AF_UNIX", authkey=b"ur3-local-policy") as listener:
        args.socket.with_name("ready.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("READY", json.dumps(meta), flush=True)
        while True:
            with listener.accept() as conn:
                while True:
                    try:
                        obs = conn.recv()
                    except (EOFError, ConnectionResetError, BrokenPipeError):
                        break
                    try:
                        actions = infer_one(obs)
                        conn.send({"actions": actions, "effective_prompt": args.expected_prompt})
                    except Exception as exc:
                        try:
                            conn.send({"error": f"{type(exc).__name__}: {exc}"})
                        except Exception:
                            pass
                        break


if __name__ == "__main__":
    main()
