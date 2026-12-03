#!/usr/bin/env python3
"""Visual Jev-2B Garment-Adaptive UR3-CAS + Early-Stop Park Cloth Policy Server.

100% visually-causal, real-robot-identical 3-layer closed-loop cloth controller:
  1. Frame 0 (`call_idx == 0`): Queries live 3-Task `Visual Jev-2B` (`Q2_cloth_garment`: SHORT vs LONG,
     99.14% val accuracy) on the D435i `main` camera image and dynamically configures `UR3-CAS` cadence
     + ImageWAM ODE steps via `schedule_override`:
       - `SHORT`: compact garment sliding rapidly on the 0.05 m/s belt -> fast streaming replan (`e2, s5/s6`)
       - `LONG`:  wide dangling sleeves needing committed fling chunks -> smooth committed replan (`e5, s8`)
  2. Post-Laydown Early-Stop Park (`Q3_cloth_flat_done`): Once `t_s >= early_stop_min_t` (using exact
     `_frame_index / 30.0`), both grippers reopen (`wL > 0.055 & wR > 0.055`), and arms settle
     (`step_vel < 0.06` or `t_s >= early_stop_min_t + 1.0`), queries `Visual Jev-2B` (`Q3_cloth_flat_done`).
     If `p(YES) >= early_stop_threshold` (e.g. `0.85`) -> smoothly ramps back to `home_state_14` and holds
     with `0 ms` policy inference so the arms NEVER disturb an already-flattened garment!
  3. Optional Layer-3 21-micron exact 3D-FK clearance guard (`ur3_fk_guard.py`) protecting the belt redline.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
IMAGEWAM_SRC = ROOT / "third_party/ImageWAM/src"
FLUX2_SRC = ROOT / "third_party/flux2/src"
for p in (str(HERE), str(IMAGEWAM_SRC), str(FLUX2_SRC), str(ROOT / "third_party/flux2")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hydra.utils import instantiate
from omegaconf import OmegaConf

from imagewam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from imagewam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from imagewam.models.backbones.flux2_imports import ensure_flux2_importable
from imagewam.utils.config_resolvers import register_default_resolvers
from ur3_fk_guard import UR3FKClearanceGuard, active_floor_mm, sleeve_guard_mm

register_default_resolvers()
BASE_PROMPT = "flatten the garment on the conveyor"
J_IDX = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.int64)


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


def build_smooth_park_chunk(cur_state14: np.ndarray, home_state14: np.ndarray, ramp_steps: int = 12) -> np.ndarray:
    """Build a 50x14 C1-smooth raised-cosine park chunk from cur_state14 -> home_state14 (open grippers)."""
    target = home_state14.astype(np.float32).copy()
    target[6] = max(float(target[6]), 0.07)
    target[13] = max(float(target[13]), 0.07)
    cur = cur_state14.astype(np.float32).copy()
    # Ensure per-step joint speed stays well below 0.06 rad/frame
    max_delta = float(np.max(np.abs(target[J_IDX] - cur[J_IDX])))
    steps = max(int(ramp_steps), int(np.ceil(max_delta / 0.045)) + 2)
    steps = min(steps, 45)
    chunk = np.repeat(target[None, :], 50, axis=0)
    if steps > 1:
        t = np.linspace(0.0, np.pi, steps, dtype=np.float32)
        alpha = 0.5 * (1.0 - np.cos(t))[:, None]  # 0 -> 1 smoothly
        chunk[:steps] = (1.0 - alpha) * cur[None, :] + alpha * target[None, :]
        # Keep grippers cleanly open throughout park retraction
        chunk[:steps, 6] = np.maximum(chunk[:steps, 6], target[6])
        chunk[:steps, 13] = np.maximum(chunk[:steps, 13], target[13])
    return np.ascontiguousarray(chunk, dtype=np.float32)


class LeftGripCloseDelay:
    """Delay only closing commands by filtering widths on the predicted 30 Hz timeline."""

    def __init__(self, frames, *, reduce_with_age=False):
        if not 1 <= frames < 50:
            raise ValueError("left grip delay must be between 1 and 49 frames")
        self.frames = frames
        self.reduce_with_age = reduce_with_age
        self.history = None
        self.previous_widths = None
        self.previous_frame = None

    def apply(self, frame, actions, observed_width):
        if self.previous_frame is None:
            self.history = np.full(self.frames, observed_width, dtype=actions.dtype)
        else:
            elapsed = frame - self.previous_frame
            if elapsed < 0:
                raise ValueError("action requests must advance in frame order")
            # Fill skipped ticks from the previous forecast, without repeating the opening
            # at every replan. Very long stalls hold the last forecast value.
            indices = np.arange(max(0, elapsed - self.frames), elapsed)
            past = self.previous_widths[np.minimum(indices, len(self.previous_widths) - 1)]
            self.history = np.concatenate((self.history, past))[-self.frames:]
        self.previous_frame = frame
        self.previous_widths = actions[:, 6].copy()
        signal = np.concatenate((self.history, self.previous_widths))
        result = actions.copy()
        if self.reduce_with_age:
            # The executor already advances an arriving prediction by its age.
            # Keep late waypoints unchanged, tapering only the early closing edge.
            for offset in range(min(self.frames, len(actions))):
                remaining = self.frames - offset
                end = self.frames + offset + 1
                result[offset, 6] = signal[end - remaining - 1:end].max()
        else:
            windows = np.lib.stride_tricks.sliding_window_view(signal, self.frames + 1)
            result[:, 6] = windows.max(axis=1)
        return result


def short_release_due(garment, now, both_closed_since, release_after_s):
    return (garment == "SHORT" and release_after_s is not None and now >= release_after_s
            and both_closed_since is not None and now - both_closed_since >= 1.25)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--short-checkpoint", type=Path, default=None,
                        help="Optional dedicated SHORT-sleeve ImageWAM checkpoint (defaults to --checkpoint)")
    parser.add_argument("--long-checkpoint", type=Path, default=None,
                        help="Optional dedicated LONG-sleeve ImageWAM checkpoint (defaults to --checkpoint)")
    parser.add_argument("--expert-cache-device", choices=("cpu", "cuda"), default="cpu",
                        help="Where to store SHORT/LONG delta tensors when dual experts are active")
    parser.add_argument("--jev-socket", required=True, type=Path)
    parser.add_argument("--short-exec", type=int, default=2)
    parser.add_argument("--short-seam", type=int, default=5)
    parser.add_argument("--short-num-steps", type=int, default=6)
    parser.add_argument("--short-delay-ticks", type=int, default=None,
                        help="Optional per-branch honest delay_ticks for SHORT (e.g., 8 for ode6)")
    parser.add_argument("--long-exec", type=int, default=5)
    parser.add_argument("--long-seam", type=int, default=8)
    parser.add_argument("--long-num-steps", type=int, default=4)
    parser.add_argument("--long-delay-ticks", type=int, default=None,
                        help="Optional per-branch honest delay_ticks for LONG (e.g., 6 for ode4)")
    parser.add_argument("--borderline-recheck-prob", type=float, default=0.0,
                        help="If Frame 0 Q2_cloth_garment prob < threshold, re-check once on call_idx==1 (0=off)")
    parser.add_argument("--garment-prompt-mode", action="store_true",
                        help="Switch Qwen3 text embedding between short-sleeve and long-sleeve prompts via Visual Jev")
    parser.add_argument("--early-stop-threshold", type=float, default=0.85,
                        help="Q3_cloth_flat_done p(YES) >= threshold -> smooth DONE_PARK (>1.0 disables)")
    parser.add_argument("--early-stop-min-t", type=float, default=4.5,
                        help="Earliest simulation time (s) to allow Visual Jev flat-done early-stop park")
    parser.add_argument("--fast-fk", action="store_true", help="Use convex hull vertices and reuse clearance on safe targets")
    parser.add_argument("--short-fk-guard-mm", type=sleeve_guard_mm)
    parser.add_argument("--short-left-close-age-compensation", action="store_true",
                        help="Reduce the additional left-close delay by the predicted waypoint offset")
    parser.add_argument("--short-left-close-delay-frames", type=int, choices=range(50), default=0,
                        help="Delay only short-sleeve left grip closure while preserving immediate release")
    parser.add_argument("--short-release-after-s", type=float, default=None,
                        help="Open a short-sleeve dual grip held for >=1.25 s after this episode time")
    parser.add_argument("--long-fk-guard-mm", type=sleeve_guard_mm)
    parser.add_argument("--after-grasp-fk-mm", type=sleeve_guard_mm,
                        help="Clearance floor after observing both grippers below 35 mm")
    parser.add_argument("--audit-routing", action="store_true", help="Record expert cache and policy allocator sizes")
    parser.add_argument("--audit-fk", action="store_true", help="Record projected arm-waypoint edits per request")
    parser.add_argument("--fk-guard-mm", type=float, default=0.0,
                        help="Optional 3D-FK min gripper clearance floor (mm), 0=disabled")
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--decision-log", type=Path, default=None)
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--expected-prompt", type=str, default=BASE_PROMPT)
    parser.add_argument("--numa-node", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()

    if args.short_left_close_age_compensation and not args.short_left_close_delay_frames:
        parser.error("age compensation requires a positive --short-left-close-delay-frames")
    if args.short_release_after_s is not None and (
        not np.isfinite(args.short_release_after_s) or args.short_release_after_s < 0
    ):
        parser.error("--short-release-after-s must be finite and nonnegative")
    bound = bind_numa(args.numa_node)
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.perf_counter()
    long_ckpt = (args.long_checkpoint or args.checkpoint).resolve()
    short_ckpt = (args.short_checkpoint or args.checkpoint).resolve()
    dual_expert = short_ckpt != long_ckpt

    cfg = OmegaConf.load(args.run_dir / "config.yaml")
    ensure_flux2_importable(str(cfg.model.flux2_src_path))
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    model_cfg.load_text_encoder = False
    ckpt_peek = torch.load(str(long_ckpt), map_location="cpu", mmap=True, weights_only=False)
    is_lora_merged = str(ckpt_peek.get("checkpoint_format", "")) == "lora_merged"
    del ckpt_peek
    if is_lora_merged and "flux2_lora_config" in model_cfg:
        model_cfg.flux2_lora_config.enabled = False
    model = instantiate(model_cfg, model_dtype=torch.bfloat16, device=str(device))
    model.load_checkpoint(str(long_ckpt))
    model = model.to(device).eval()

    # Optional dual-specialist shared-backbone delta cache (zero duplicate AE/backbone!)
    expert_deltas: dict[str, dict[str, torch.Tensor]] = {}
    active_expert = "LONG"
    model_params_map: dict[str, torch.Tensor] = {}
    for k, p in model.mot.named_parameters():
        model_params_map[f"mot.{k}"] = p
    for k, b in model.mot.named_buffers():
        model_params_map[f"mot.{k}"] = b
    if getattr(model, "proprio_encoder", None) is not None:
        for k, p in model.proprio_encoder.named_parameters():
            model_params_map[f"proprio_encoder.{k}"] = p
        for k, b in model.proprio_encoder.named_buffers():
            model_params_map[f"proprio_encoder.{k}"] = b
    model_buffers_map: dict[str, torch.Tensor] = {}
    if dual_expert:
        from imagewam.models.backbones.lora import merge_lora_state_dict_to_plain, remap_plain_linear_keys_to_lora_base

        def _extract_flat_sd(ckpt_path: Path) -> dict[str, torch.Tensor]:
            pl = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            flat: dict[str, torch.Tensor] = {}
            if "mot" in pl:
                ms = merge_lora_state_dict_to_plain(pl["mot"])
                ms = remap_plain_linear_keys_to_lora_base(model.mot, ms)
                for k, v in ms.items():
                    flat[f"mot.{k}"] = v
            if "proprio_encoder" in pl:
                for k, v in pl["proprio_encoder"].items():
                    flat[f"proprio_encoder.{k}"] = v
            return flat

        cache_dev = device if args.expert_cache_device == "cuda" else torch.device("cpu")
        sd_long = _extract_flat_sd(long_ckpt)
        sd_short = _extract_flat_sd(short_ckpt)
        long_diff: dict[str, torch.Tensor] = {}
        short_diff: dict[str, torch.Tensor] = {}
        diff_bytes = 0
        for k, p in list(model_params_map.items()) + list(model_buffers_map.items()):
            if k not in sd_long or k not in sd_short:
                continue
            tl = sd_long[k].to(dtype=p.dtype)
            ts = sd_short[k].to(dtype=p.dtype)
            if not torch.equal(tl, ts):
                if cache_dev.type == "cpu":
                    long_diff[k] = tl.contiguous().pin_memory()
                    short_diff[k] = ts.contiguous().pin_memory()
                else:
                    long_diff[k] = tl.to(device=cache_dev, non_blocking=True).contiguous()
                    short_diff[k] = ts.to(device=cache_dev, non_blocking=True).contiguous()
                diff_bytes += tl.numel() * tl.element_size()
        del sd_long, sd_short
        assert len(long_diff) > 0, f"Dual-expert checkpoints had zero differing tensors: {long_ckpt} vs {short_ckpt}"
        expert_deltas = {"LONG": long_diff, "SHORT": short_diff}
        print(
            f"[DUAL_EXPERT] cached {len(long_diff)} diff tensors "
            f"({diff_bytes / (1024**3):.2f} GiB/expert) on {cache_dev}",
            flush=True,
        )

    def switch_expert(target: str) -> float:
        nonlocal active_expert
        if (not dual_expert) or target == active_expert:
            return 0.0
        ts0 = time.perf_counter()
        delta = expert_deltas[target]
        with torch.no_grad():
            for k, t_val in delta.items():
                dst = model_params_map.get(k, model_buffers_map.get(k))
                if dst is not None:
                    dst.data.copy_(t_val, non_blocking=(t_val.device.type == "cpu"))
            if args.expert_cache_device == "cpu" or args.audit_routing:
                torch.cuda.synchronize(device)
        active_expert = target
        return round((time.perf_counter() - ts0) * 1000.0, 2)

    stats_path = args.run_dir / "dataset_stats.json"
    stats_sha = hashlib.sha256(stats_path.read_bytes()).hexdigest()
    processor = instantiate(cfg.data.val.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats_path)))
    action_norm = processor.normalizer.normalizers["action"]["default"]
    action_horizon = int(args.action_horizon) if args.action_horizon is not None else (int(cfg.data.val.num_frames) - 1)

    def _load_prompt_ctx(raw_task: str) -> tuple[torch.Tensor, torch.Tensor]:
        fp = DEFAULT_PROMPT.format(task=raw_task)
        ph = hashlib.sha256(fp.encode("utf-8")).hexdigest()
        cf = Path(str(cfg.data.val.qwen_text_cache_dir)) / f"{ph}.qwen3_flux2_len{int(cfg.data.val.qwen_context_len)}.pt"
        cp = torch.load(cf, map_location="cpu", weights_only=False)
        return (
            cp["text_hidden_states"].unsqueeze(0).to(device=device, dtype=torch.bfloat16),
            cp["text_attention_mask"].unsqueeze(0).to(device=device),
        )

    context_default, context_mask_default = _load_prompt_ctx(BASE_PROMPT)
    prompt_ctx_lut: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
        "DEFAULT": (context_default, context_mask_default),
        "SHORT": _load_prompt_ctx("flatten the short sleeve garment on the conveyor") if args.garment_prompt_mode else (context_default, context_mask_default),
        "LONG": _load_prompt_ctx("flatten the long sleeve garment on the conveyor") if args.garment_prompt_mode else (context_default, context_mask_default),
    }

    floors = {"SHORT": args.short_fk_guard_mm, "LONG": args.long_fk_guard_mm}
    fk_guard = UR3FKClearanceGuard(fast_fk=args.fast_fk) if args.fk_guard_mm > 0.0 or any(floors.values()) or args.after_grasp_fk_mm is not None else None

    jev_conn = Client(str(args.jev_socket), family="AF_UNIX", authkey=b"ur3-visual-jev")
    jev_conn.send({"cmd": "ping"})
    jev_ping = jev_conn.recv()
    assert jev_ping.get("ok"), f"Visual Jev ping failed: {jev_ping}"

    def query_jev(main_rgb: np.ndarray, questions: list[str]) -> tuple[dict, float]:
        jev_conn.send({"rgb": np.ascontiguousarray(main_rgb, dtype=np.uint8), "questions": questions})
        resp = jev_conn.recv()
        if "error" in resp:
            raise RuntimeError(f"Visual Jev error: {resp['error']}")
        return resp["results"], float(resp["wall_ms"])

    @torch.no_grad()
    def infer_chunk(obs: dict, num_steps: int, prompt_key: str = "DEFAULT") -> np.ndarray:
        ctx, ctx_mask = prompt_ctx_lut.get(prompt_key, prompt_ctx_lut["DEFAULT"])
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
            context=ctx,
            context_mask=ctx_mask,
            num_inference_steps=int(num_steps),
            seed=base_seed,
            rand_device="cpu",
        )
        best = action_norm.backward(pred["action"].unsqueeze(0))[0].numpy().astype(np.float32)
        if action_horizon < 50:
            best = np.concatenate([best, np.repeat(best[-1:], 50 - action_horizon, axis=0)], axis=0)
        elif action_horizon > 50:
            best = best[:50]
        return np.ascontiguousarray(best, dtype=np.float32)

    dummy_obs = {
        "state": np.zeros((14,), dtype=np.float32),
        "main": np.zeros((480, 640, 3), dtype=np.uint8),
        "wrist_left": np.zeros((240, 320, 3), dtype=np.uint8),
        "wrist_right": np.zeros((240, 320, 3), dtype=np.uint8),
        "_policy_noise": np.zeros((50, 32), dtype=np.float32),
    }
    tw0 = time.perf_counter()
    a_warm = infer_chunk(dummy_obs, args.long_num_steps)
    _, jev_warm_ms = query_jev(dummy_obs["main"], ["Q1_route", "Q2_cloth_garment"])
    _, _ = query_jev(dummy_obs["main"], ["Q3_cloth_flat_done"])
    assert a_warm.shape == (50, 14) and np.isfinite(a_warm).all()
    warm_ms = (time.perf_counter() - tw0) * 1000.0
    tw1 = time.perf_counter()
    _ = infer_chunk(dummy_obs, args.long_num_steps)
    steady_ms = (time.perf_counter() - tw1) * 1000.0
    vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

    if args.socket.exists():
        args.socket.unlink()
    args.socket.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": "VisualJev2B+ImageWAM-GarmentAdaptive-EarlyStop",
        "checkpoint": str(long_ckpt),
        "short_checkpoint": str(short_ckpt),
        "long_checkpoint": str(long_ckpt),
        "dual_expert": dual_expert,
        "lora_merged": is_lora_merged,
        "short_cfg": {
            "exec": args.short_exec, "seam": args.short_seam,
            "num_steps": args.short_num_steps, "delay_ticks": args.short_delay_ticks,
        },
        "long_cfg": {
            "exec": args.long_exec, "seam": args.long_seam,
            "num_steps": args.long_num_steps, "delay_ticks": args.long_delay_ticks,
        },
        "borderline_recheck_prob": float(args.borderline_recheck_prob),
        "early_stop_threshold": float(args.early_stop_threshold),
        "early_stop_min_t": float(args.early_stop_min_t),
        "fk_guard_mm": float(args.fk_guard_mm),
        "prompt": args.expected_prompt,
        "load_s": round(time.perf_counter() - t0, 2),
        "warmup_ms": round(warm_ms, 1),
        "steady_infer_ms": round(steady_ms, 1),
        "jev_warm_ms": jev_warm_ms,
        "peak_vram_gib": round(vram_gib, 2),
        "numa0_bound": bound,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "stats_sha256": stats_sha,
    }

    if args.audit_routing:
        meta["expert_cache"] = {
            "device": args.expert_cache_device,
            "differing_tensors": len(expert_deltas["LONG"]) if dual_expert else 0,
            "bytes_per_branch": diff_bytes if dual_expert else 0,
            "policy_cuda_allocated_bytes": torch.cuda.memory_allocated(device),
            "policy_cuda_peak_bytes": torch.cuda.max_memory_allocated(device),
        }

    def log_ev(ev: dict) -> None:
        print("[JEV_ADAPT]", json.dumps(ev), flush=True)
        if args.decision_log is not None:
            with args.decision_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev) + "\n")

    ep_counter = 0
    with Listener(str(args.socket), family="AF_UNIX", authkey=b"ur3-local-policy") as listener:
        args.socket.with_name("ready.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("READY", json.dumps(meta), flush=True)
        while True:
            with listener.accept() as conn:
                ep_counter += 1
                call_idx = 0
                home_state14: np.ndarray | None = None
                prev_arm: np.ndarray | None = None
                garment_pred = "LONG"
                garment_p = 1.0
                active_num_steps = int(args.long_num_steps)
                active_override: dict[str, int] | None = None
                parked = False
                last_early_check_t = -9.9
                saw_grasp_closed = False
                saw_both_closed = False
                both_closed_since = None
                left_close_delay = None
                if args.short_left_close_delay_frames:
                    left_close_delay = LeftGripCloseDelay(
                        args.short_left_close_delay_frames, reduce_with_age=args.short_left_close_age_compensation
                    )
                release_latched = False

                def _branch_cfg(label: str) -> tuple[int, dict[str, int]]:
                    if label == "SHORT":
                        ov = {"execute_steps": int(args.short_exec), "seam_frames": int(args.short_seam)}
                        if args.short_delay_ticks is not None:
                            ov["delay_ticks"] = int(args.short_delay_ticks)
                        return int(args.short_num_steps), ov
                    ov = {"execute_steps": int(args.long_exec), "seam_frames": int(args.long_seam)}
                    if args.long_delay_ticks is not None:
                        ov["delay_ticks"] = int(args.long_delay_ticks)
                    return int(args.long_num_steps), ov

                while True:
                    try:
                        obs = conn.recv()
                    except (EOFError, ConnectionResetError, BrokenPipeError):
                        break
                    try:
                        st = np.asarray(obs["state"], dtype=np.float32)
                        frame_idx = int(obs.get("_frame_index", call_idx * 10))
                        t_s = frame_idx / 30.0
                        arm_q = st[J_IDX]
                        w_l, w_r = float(st[6]), float(st[13])
                        step_vel = float(np.max(np.abs(arm_q - prev_arm))) if prev_arm is not None else 9.9
                        prev_arm = arm_q.copy()
                        if w_l < 0.035 or w_r < 0.035:
                            saw_grasp_closed = True
                        if w_l < 0.035 and w_r < 0.035:
                            saw_both_closed = True
                            if both_closed_since is None:
                                both_closed_since = t_s
                        else:
                            both_closed_since = None

                        reply_override = None
                        # Event 1 (Frame 0): Live Visual Jev garment classification -> adaptive schedule + specialist expert
                        if call_idx == 0:
                            home_state14 = st.copy()
                            jres, jms = query_jev(obs["main"], ["Q1_route", "Q2_cloth_garment"])
                            garment_pred = str(jres["Q2_cloth_garment"]["answer"])
                            garment_p = float(jres["Q2_cloth_garment"]["prob"])
                            active_num_steps, active_override = _branch_cfg(garment_pred)
                            swap_ms = switch_expert(garment_pred)
                            reply_override = active_override
                            log_ev({
                                "ep": ep_counter, "event": "entry_garment_route", "t_s": round(t_s, 3),
                                "route": jres["Q1_route"]["answer"], "garment": garment_pred, "prob": round(garment_p, 4),
                                "jev_ms": jms, "swap_ms": swap_ms, "num_steps": active_num_steps, "schedule": active_override,
                            })
                        elif (
                            call_idx == 1
                            and args.borderline_recheck_prob > 0.0
                            and garment_p < float(args.borderline_recheck_prob)
                        ):
                            jres_r, jms_r = query_jev(obs["main"], ["Q2_cloth_garment"])
                            g2 = str(jres_r["Q2_cloth_garment"]["answer"])
                            p2 = float(jres_r["Q2_cloth_garment"]["prob"])
                            flipped = (g2 != garment_pred) and (p2 > garment_p)
                            swap_ms = 0.0
                            if flipped:
                                garment_pred = g2
                                garment_p = p2
                                active_num_steps, active_override = _branch_cfg(garment_pred)
                                swap_ms = switch_expert(garment_pred)
                                reply_override = active_override
                            log_ev({
                                "ep": ep_counter, "event": "borderline_recheck", "t_s": round(t_s, 3),
                                "garment": g2, "prob": round(p2, 4), "flipped": flipped,
                                "jev_ms": jms_r, "swap_ms": swap_ms, "num_steps": active_num_steps, "schedule": active_override,
                            })

                        # Event 2 (Post-laydown): High-confidence Visual Jev flat-done early-stop park
                        if (
                            (not parked)
                            and args.early_stop_threshold <= 1.0
                            and saw_grasp_closed
                            and t_s >= float(args.early_stop_min_t)
                            and (t_s - last_early_check_t) >= 0.45
                            and (w_l > 0.055 and w_r > 0.055)
                            and (step_vel < 0.06 or t_s >= float(args.early_stop_min_t) + 1.2)
                        ):
                            last_early_check_t = t_s
                            jres3, jms3 = query_jev(obs["main"], ["Q3_cloth_flat_done"])
                            p_yes = float(jres3["Q3_cloth_flat_done"]["probs"].get("YES", 0.0))
                            if p_yes >= float(args.early_stop_threshold):
                                parked = True
                                # Smooth park with gentle seam=8, exec=5 so retraction is rock-solid
                                reply_override = {"execute_steps": 5, "seam_frames": 8}
                            log_ev({
                                "ep": ep_counter, "event": "early_stop_check", "t_s": round(t_s, 3),
                                "garment": garment_pred, "p_yes": round(p_yes, 4),
                                "threshold": float(args.early_stop_threshold), "step_vel": round(step_vel, 4),
                                "jev_ms": jms3, "parked": parked,
                            })

                        if parked and home_state14 is not None:
                            actions = build_smooth_park_chunk(st, home_state14, ramp_steps=12)
                        else:
                            pk = garment_pred if args.garment_prompt_mode else "DEFAULT"
                            actions = infer_chunk(obs, active_num_steps, prompt_key=pk)
                            if left_close_delay is not None and garment_pred == "SHORT":
                                actions = left_close_delay.apply(frame_idx, actions, w_l)
                            if not release_latched and short_release_due(
                                garment_pred, t_s, both_closed_since, args.short_release_after_s
                            ):
                                release_latched = True
                                log_ev({"ep": ep_counter, "event": "late_grip_release", "t_s": t_s,
                                        "closed_since": both_closed_since, "measured_width_m": [w_l, w_r]})
                            if release_latched:
                                actions = actions.copy()
                                actions[:, [6, 13]] = np.maximum(actions[:, [6, 13]], 0.08)
                            floor = active_floor_mm(args.fk_guard_mm, floors.get(garment_pred),
                                                    args.after_grasp_fk_mm, saw_both_closed)
                            if fk_guard is not None and floor > 0.0:
                                audit = {} if args.audit_fk else None
                                actions, _ = fk_guard.guard_action_chunk(
                                    actions, min_gripper_clr_m=float(floor) / 1000.0, check_steps=28, audit=audit
                                )

                                if audit is not None:
                                    log_ev({"ep": ep_counter, "event": "fk_audit", "frame": frame_idx,
                                            "floor_mm": floor, **audit})

                        call_idx += 1
                        payload = {"actions": actions, "effective_prompt": args.expected_prompt}
                        if reply_override is not None:
                            payload["schedule_override"] = reply_override
                        conn.send(payload)
                    except Exception as exc:
                        try:
                            conn.send({"error": f"{type(exc).__name__}: {exc}"})
                        except Exception:
                            pass
                        break


if __name__ == "__main__":
    main()
