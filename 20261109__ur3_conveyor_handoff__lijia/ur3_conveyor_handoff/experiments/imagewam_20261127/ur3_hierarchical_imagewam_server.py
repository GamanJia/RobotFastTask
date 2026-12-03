#!/usr/bin/env python3
"""Visual-Gated Hierarchical Two-Pass ImageWAM Policy Server (100% Pure Vision + Proprioception).

Speaks the exact AF_UNIX multiprocessing.connection protocol (authkey=b"ur3-local-policy")
used by `ur3_cas_executor.py` / `eval_imagewam.py` with ZERO simulator or scoring edits:
- Stage 1 (t = 0.0 -> ~5.0s): Runs untouched Pass-1 ImageWAM Champion (0% Pass-1 dilution!).
- Gate (t ~ 5.0-5.2s, once grippers open after Pass-1 release and arms settle near q_park):
  Evaluates our zero-leakage Pure-RGB Overhead Flatness Verifier V(cam_high) (~2.5 ms).
  - If V(cam_high) >= gate_threshold (already flat): locks DONE_PARK (Pass-1 holds q_park).
  - If V(cam_high) < gate_threshold (half-flat/crumpled): switches IMMEDIATELY (0.0s hesitation!)
    to our dedicated 100% fast_pull_v2_hiclr Pass-2 ImageWAM Specialist (calm 35-50mm/s, 15.73mm clr).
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

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[2]
IMAGEWAM_SRC = ROOT / "third_party/ImageWAM/src"
FLUX2_SRC = ROOT / "third_party/flux2/src"
COV65_DIR = ROOT / "experiments/ur3_cov65_20261127"
for p in (str(IMAGEWAM_SRC), str(FLUX2_SRC), str(ROOT / "third_party/flux2"), str(COV65_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hydra.utils import instantiate
from omegaconf import OmegaConf

from imagewam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from imagewam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from imagewam.models.backbones.flux2_imports import ensure_flux2_importable
from imagewam.utils.config_resolvers import register_default_resolvers
from train_belt_roi_flatness_gate import BeltRoiFlatnessNet, crop_belt_roi_rgb
from train_overhead_flatness_gate import OverheadFlatnessNet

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
    def _prep(arr: np.ndarray, size: list[int]) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).to(
            device=device, dtype=torch.float32
        ) / 255.0
        if t.shape[-2:] != (240, 320):
            t = TF.resize(t, size=[240, 320], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
        return TF.resize(t, size=size, interpolation=TF.InterpolationMode.BILINEAR, antialias=True)

    cam_top = _prep(main_rgb, [192, 256])
    cam_left = _prep(left_rgb, [96, 128])
    cam_right = _prep(right_rgb, [96, 128])
    bottom = torch.cat([cam_left, cam_right], dim=-1)
    comp = torch.cat([cam_top, bottom], dim=-2)
    return (comp * 2.0 - 1.0).to(dtype=dtype)


def load_imagewam_model(run_dir: Path, ckpt_path: Path, device: torch.device):
    cfg = OmegaConf.load(run_dir / "config.yaml")
    ensure_flux2_importable(str(cfg.model.flux2_src_path))
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    model_cfg.load_text_encoder = False
    ckpt_peek = torch.load(str(ckpt_path), map_location="cpu", mmap=True, weights_only=False)
    is_lora_merged = str(ckpt_peek.get("checkpoint_format", "")) == "lora_merged"
    del ckpt_peek
    if is_lora_merged and "flux2_lora_config" in model_cfg:
        model_cfg.flux2_lora_config.enabled = False
    model = instantiate(model_cfg, model_dtype=torch.bfloat16, device=str(device))
    model.load_checkpoint(str(ckpt_path))
    model = model.to(device).eval()
    return model, cfg, is_lora_merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--pass2-run-dir", required=True, type=Path)
    parser.add_argument("--pass2-checkpoint", required=True, type=Path)
    parser.add_argument("--gate-checkpoint", required=True, type=Path)
    parser.add_argument("--gate-threshold", type=float, default=0.62)
    parser.add_argument("--min-gate-call", type=int, default=15, help="Earliest UR3-CAS d6 call (15*10=150 frames = 5.00s, arms clear of cloth)")
    parser.add_argument("--max-gate-call", type=int, default=16, help="Latest call to force gate check once grippers open (16*10=160 = 5.33s)")
    parser.add_argument("--pass2-speedup", type=float, default=1.0, help="Optional tempo multiplier (>1.0) on Pass-2 chunk only so calm v2_hiclr finishes inside 8.0s cap")
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--gate-log", type=Path, default=None)
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--expected-prompt", type=str, default=BASE_PROMPT)
    parser.add_argument("--numa-node", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()

    bound = bind_numa(args.numa_node)
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.perf_counter()
    model_p1, cfg_p1, merged_p1 = load_imagewam_model(args.run_dir, args.checkpoint, device)
    model_p2, cfg_p2, merged_p2 = load_imagewam_model(args.pass2_run_dir, args.pass2_checkpoint, device)

    stats_p1 = args.run_dir / "dataset_stats.json"
    stats_p2 = args.pass2_run_dir / "dataset_stats.json"
    sha_p1 = hashlib.sha256(stats_p1.read_bytes()).hexdigest()
    sha_p2 = hashlib.sha256(stats_p2.read_bytes()).hexdigest()
    assert sha_p1 == sha_p2, f"Stats mismatch between Pass-1 ({sha_p1}) and Pass-2 ({sha_p2})!"

    processor = instantiate(cfg_p1.data.val.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats_p1)))
    action_norm = processor.normalizer.normalizers["action"]["default"]
    action_horizon = int(args.action_horizon) if args.action_horizon is not None else (int(cfg_p1.data.val.num_frames) - 1)

    full_prompt = DEFAULT_PROMPT.format(task=BASE_PROMPT)
    prompt_hash = hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()
    cache_file = Path(str(cfg_p1.data.val.qwen_text_cache_dir)) / f"{prompt_hash}.qwen3_flux2_len{int(cfg_p1.data.val.qwen_context_len)}.pt"
    cache_payload = torch.load(cache_file, map_location="cpu", weights_only=False)
    context = cache_payload["text_hidden_states"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    context_mask = cache_payload["text_attention_mask"].unsqueeze(0).to(device=device)

    # Load Pure-RGB Flatness Gate V(cam_high) — supports both v2 BeltRoiFlatnessNet & v1 OverheadFlatnessNet
    gate_ckpt = torch.load(str(args.gate_checkpoint), map_location=device, weights_only=False)
    gate_model_type = str(gate_ckpt.get("model_type", "OverheadFlatnessNet"))
    if gate_model_type == "BeltRoiFlatnessNet":
        gate_net = BeltRoiFlatnessNet(pretrained=False).to(device).eval()
        gate_roi_xyxy = tuple(int(v) for v in gate_ckpt.get("belt_roi_xyxy", (0, 196, 640, 420)))
        gate_resize_hw = tuple(int(v) for v in gate_ckpt.get("belt_resize_hw", (192, 512)))
    else:
        gate_net = OverheadFlatnessNet(pretrained=False).to(device).eval()
        gate_roi_xyxy = None
        gate_resize_hw = (224, 224)
    gate_net.load_state_dict(gate_ckpt["state_dict"])
    g_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    g_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def eval_gate_rgb(main_rgb: np.ndarray) -> tuple[float, float]:
        if gate_roi_xyxy is not None:
            im = crop_belt_roi_rgb(main_rgb, roi_xyxy=gate_roi_xyxy, resize_hw=gate_resize_hw)
        else:
            im = cv2.resize(main_rgb, (224, 224), interpolation=cv2.INTER_AREA)
        x = (torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0 - g_mean) / g_std
        pcov, plogit = gate_net(x)
        return float(pcov.item()), float(torch.sigmoid(plogit).item())

    @torch.no_grad()
    def infer_model(model, obs: dict) -> np.ndarray:
        state_np = np.asarray(obs["state"], dtype=np.float32)
        state_batch = {"state": {"default": torch.from_numpy(state_np).unsqueeze(0)}}
        state_batch = processor.action_state_transform(state_batch)
        state_batch = processor.normalizer.forward(state_batch)
        proprio = state_batch["state"]["default"]
        img = build_compact_288x256_tensor(
            obs["main"], obs["wrist_left"], obs["wrist_right"], device=device, dtype=torch.bfloat16
        )
        noise = obs.get("_policy_noise")
        if noise is not None:
            base_seed = int(
                np.frombuffer(np.asarray(noise, dtype=np.float32)[:2, :2].tobytes(), dtype=np.uint32).sum()
            ) & 0x7FFFFFFF
        else:
            base_seed = 42
        pred = model.infer_action(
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
        raw_act = pred["action"]
        best = action_norm.backward(raw_act.unsqueeze(0))[0].numpy().astype(np.float32)
        if action_horizon < 50:
            best = np.concatenate([best, np.repeat(best[-1:], 50 - action_horizon, axis=0)], axis=0)
        elif action_horizon > 50:
            best = best[:50]
        return np.ascontiguousarray(best, dtype=np.float32)

    # Warmup both models + gate
    dummy_obs = {
        "state": np.zeros((14,), dtype=np.float32),
        "main": np.zeros((480, 640, 3), dtype=np.uint8),
        "wrist_left": np.zeros((240, 320, 3), dtype=np.uint8),
        "wrist_right": np.zeros((240, 320, 3), dtype=np.uint8),
        "_policy_noise": np.zeros((50, 32), dtype=np.float32),
    }
    tw0 = time.perf_counter()
    a1 = infer_model(model_p1, dummy_obs)
    a2 = infer_model(model_p2, dummy_obs)
    _ = eval_gate_rgb(dummy_obs["main"])
    assert a1.shape == (50, 14) and a2.shape == (50, 14) and np.isfinite(a1).all() and np.isfinite(a2).all()
    warm_ms = (time.perf_counter() - tw0) * 1000.0
    tw1 = time.perf_counter()
    _ = infer_model(model_p1, dummy_obs)
    steady_ms = (time.perf_counter() - tw1) * 1000.0
    vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

    if args.socket.exists():
        args.socket.unlink()
    args.socket.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": "ImageWAM-Hierarchical-TwoPass",
        "pass1_checkpoint": str(args.checkpoint.resolve()),
        "pass2_checkpoint": str(args.pass2_checkpoint.resolve()),
        "gate_checkpoint": str(args.gate_checkpoint.resolve()),
        "gate_model_type": gate_model_type,
        "gate_roi_xyxy": list(gate_roi_xyxy) if gate_roi_xyxy is not None else None,
        "gate_resize_hw": list(gate_resize_hw),
        "gate_threshold": float(args.gate_threshold),
        "min_gate_call": int(args.min_gate_call),
        "max_gate_call": int(args.max_gate_call),
        "lora_merged": bool(merged_p1 and merged_p2),
        "action_horizon": action_horizon,
        "num_steps": int(args.num_steps),
        "prompt": args.expected_prompt,
        "load_s": round(time.perf_counter() - t0, 2),
        "warmup_ms": round(warm_ms, 1),
        "steady_infer_ms": round(steady_ms, 1),
        "peak_vram_gib": round(vram_gib, 2),
        "numa0_bound": bound,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "stats_sha256": sha_p1,
    }

    ep_counter = 0
    arm_idx = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.int64)
    with Listener(str(args.socket), family="AF_UNIX", authkey=b"ur3-local-policy") as listener:
        args.socket.with_name("ready.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("READY", json.dumps(meta), flush=True)
        while True:
            with listener.accept() as conn:
                ep_counter += 1
                stage = "PASS1"
                call_idx = 0
                prev_arm = None
                gate_event = None
                pass2_saw_closed = False
                while True:
                    try:
                        obs = conn.recv()
                    except (EOFError, ConnectionResetError, BrokenPipeError):
                        break
                    try:
                        st = np.asarray(obs["state"], dtype=np.float32)
                        arm_q = st[arm_idx]
                        w_l, w_r = float(st[6]), float(st[13])
                        step_vel = float(np.max(np.abs(arm_q - prev_arm))) if prev_arm is not None else 9.9
                        prev_arm = arm_q.copy()

                        if stage == "PASS1" and call_idx >= args.min_gate_call:
                            grippers_open = (w_l > 0.055 and w_r > 0.055)
                            settled = (step_vel < 0.18) or (call_idx >= args.max_gate_call)
                            if grippers_open and settled:
                                v_cov, v_flat_p = eval_gate_rgb(obs["main"])
                                trigger = v_cov < float(args.gate_threshold)
                                stage = "PASS2" if trigger else "DONE_PARK"
                                gate_event = {
                                    "ep": ep_counter,
                                    "call_idx": call_idx,
                                    "approx_t_s": round(call_idx * 10.0 / 30.0, 2),
                                    "v_pred_cov": round(v_cov, 4),
                                    "v_flat_prob": round(v_flat_p, 4),
                                    "threshold": float(args.gate_threshold),
                                    "decision": stage,
                                    "step_vel": round(step_vel, 4),
                                }
                                print("[GATE]", json.dumps(gate_event), flush=True)
                                if args.gate_log is not None:
                                    with args.gate_log.open("a") as gf:
                                        gf.write(json.dumps(gate_event) + "\n")

                        elif stage == "PASS2":
                            if w_l < 0.025 or w_r < 0.025:
                                pass2_saw_closed = True
                            elif pass2_saw_closed and (w_l > 0.055 and w_r > 0.055):
                                stage = "DONE_PARK"
                                done_ev = {
                                    "ep": ep_counter,
                                    "call_idx": call_idx,
                                    "approx_t_s": round(call_idx * 10.0 / 30.0, 2),
                                    "decision": "PASS2_RELEASED_TO_PARK",
                                }
                                print("[GATE]", json.dumps(done_ev), flush=True)
                                if args.gate_log is not None:
                                    with args.gate_log.open("a") as gf:
                                        gf.write(json.dumps(done_ev) + "\n")

                        active_model = model_p2 if stage == "PASS2" else model_p1
                        actions = infer_model(active_model, obs)
                        if stage == "PASS2" and float(args.pass2_speedup) > 1.001:
                            # Resample Pass-2 chunk cleanly in time (linear joints, nearest grippers)
                            sp = float(args.pass2_speedup)
                            n_act = actions.shape[0]
                            src_t = np.arange(n_act, dtype=np.float32)
                            dst_t = np.clip(src_t * sp, 0.0, float(n_act - 1))
                            resampled = np.empty_like(actions)
                            for d in range(actions.shape[1]):
                                if d in (6, 13):
                                    resampled[:, d] = actions[np.rint(dst_t).astype(np.int64), d]
                                else:
                                    resampled[:, d] = np.interp(dst_t, src_t, actions[:, d])
                            actions = np.ascontiguousarray(resampled, dtype=np.float32)
                        conn.send({"actions": actions, "effective_prompt": args.expected_prompt})
                        call_idx += 1
                    except Exception as exc:
                        try:
                            conn.send({"error": f"{type(exc).__name__}: {exc}"})
                        except Exception:
                            pass
                        break


if __name__ == "__main__":
    main()
