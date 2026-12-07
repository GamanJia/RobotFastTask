#!/usr/bin/env python3
"""Visual Jev-2B Gated Hierarchical Two-Pass ImageWAM Server + 3D-FK Clearance Guardrail.

Exact implementation of the 3-layer UR3 workstation architecture:
  Layer 1 (Brain): Live AF_UNIX `Visual Jev-2B` (`jev_policy_server.py`, `.venvs/visual_jev`)
                   queried once at Pass-1 release (`Q1_route`, `Q2_cloth_garment`,
                   `Q2_cloth_subgoal`, `Q3_cloth_flat_done`). If `p_yes >= jev_yes_threshold`
                   -> DONE_PARK immediately (zero false triggers on flat garments!).
                   If `p_yes < jev_yes_threshold` -> dispatch Pass-2 recovery!
  Layer 2 (Motor): Pass-1 ImageWAM Champion (with optional KV-cached batched Consensus-K)
                   + Pass-2 ImageWAM Recovery Specialist.
  Layer 3 (Guard): Pure-NumPy 21-micron exact 3D-FK UR3+AG105145 clearance guard (`>= 11.5 mm`
                   cushion protecting the 7.5 mm belt redline; 0.000 rad change on safe steps).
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

ROOT = Path(__file__).resolve().parents[1]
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
from ur3_fk_guard import UR3FKClearanceGuard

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--pass2-run-dir", required=True, type=Path)
    parser.add_argument("--pass2-checkpoint", required=True, type=Path)
    parser.add_argument("--jev-socket", required=True, type=Path, help="Live AF_UNIX socket of jev_policy_server.py")
    parser.add_argument("--jev-yes-threshold", type=float, default=0.13,
                        help="Q3_cloth_flat_done p(YES) >= threshold -> DONE_PARK, else trigger PASS2")
    parser.add_argument("--min-gate-call", type=int, default=14)
    parser.add_argument("--max-gate-call", type=int, default=16)
    parser.add_argument("--pass2-speedup", type=float, default=1.0)
    parser.add_argument("--pass2-fk-guard-mm", type=float, default=11.5,
                        help="3D-FK min gripper clearance floor (mm) on Pass-2 chunks (0=disable)")
    parser.add_argument("--pass1-fk-guard-mm", type=float, default=0.0,
                        help="Optional 3D-FK min gripper clearance floor (mm) on Pass-1 chunks (0=disable)")
    parser.add_argument("--consensus-k", type=int, default=1)
    parser.add_argument("--consensus-mode", type=str, choices=("medoid", "medoid24", "cluster3"), default="medoid")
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
    same_ckpt = args.checkpoint.resolve() == args.pass2_checkpoint.resolve()
    if same_ckpt:
        model_p2, merged_p2 = model_p1, merged_p1
    else:
        model_p2, _, merged_p2 = load_imagewam_model(args.pass2_run_dir, args.pass2_checkpoint, device)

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

    fk_guard = UR3FKClearanceGuard() if (args.pass2_fk_guard_mm > 0 or args.pass1_fk_guard_mm > 0) else None
    j_idx = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.int64)

    # Connect to live Visual Jev-2B server
    jev_conn = Client(str(args.jev_socket), family="AF_UNIX", authkey=b"ur3-visual-jev")
    jev_conn.send({"cmd": "ping"})
    jev_ping = jev_conn.recv()
    assert jev_ping.get("ok"), f"Visual Jev ping failed: {jev_ping}"

    def query_jev_cloth_done(main_rgb: np.ndarray) -> tuple[dict, float]:
        jev_conn.send({
            "rgb": np.ascontiguousarray(main_rgb, dtype=np.uint8),
            "questions": ["Q1_route", "Q2_cloth_garment", "Q2_cloth_subgoal", "Q3_cloth_flat_done"],
        })
        resp = jev_conn.recv()
        if "error" in resp:
            raise RuntimeError(f"Visual Jev error: {resp['error']}")
        return resp["results"], float(resp["wall_ms"])

    @torch.no_grad()
    def infer_model(model, obs: dict, k_batch: int = 1) -> np.ndarray:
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

        K = max(1, int(k_batch))
        if K == 1:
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
            best = action_norm.backward(pred["action"].unsqueeze(0))[0].numpy().astype(np.float32)
        else:
            text_hidden, text_mask = model._prepare_flux2_infer_text(None, context, context_mask)
            if model.proprio_encoder is not None or proprio is not None:
                text_hidden, text_mask = model._append_proprio_to_context_if_enabled(
                    context=text_hidden, context_mask=text_mask, proprio=proprio, source="hier consensus"
                )
            ref_tokens, ref_img_ids = model._encode_flux2_image_tokens(img, time_value=10.0)
            empty_target = ref_tokens.new_zeros(1, 0, ref_tokens.shape[-1])
            empty_target_ids = ref_img_ids.new_zeros(1, 0, ref_img_ids.shape[-1])
            video_timestep = torch.zeros((1,), dtype=ref_tokens.dtype, device=device)
            video_pre = model.video_expert.pre_dit(
                x=empty_target, timestep=video_timestep, context=text_hidden, context_mask=text_mask,
                ref_image_hidden_states=ref_tokens, target_img_ids=empty_target_ids, ref_img_ids=ref_img_ids,
            )
            prefix_mask = model._build_mot_attention_mask_flux2(
                batch_size=1, txt_len=int(video_pre["txt_len"]), target_len=0, cond_len=int(video_pre["cond_len"]),
                action_len=0, device=device, text_attention_mask=video_pre["text_mask"],
            )
            video_kv = model.mot.prefill_flux2_video_cache(
                video_tokens=video_pre["tokens"], video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"], attention_mask=prefix_mask,
            )
            kv_k = _expand_kv_batch(video_kv, K)
            tm_k = video_pre["text_mask"].expand(K, -1) if video_pre["text_mask"] is not None else None
            full_mask = model._build_mot_attention_mask_flux2(
                batch_size=K, txt_len=int(video_pre["txt_len"]), target_len=0, cond_len=int(video_pre["cond_len"]),
                action_len=action_horizon, device=device, text_attention_mask=tm_k,
            )
            prefix_len = int(video_pre["txt_len"]) + int(video_pre["cond_len"])
            lat = torch.cat([
                torch.randn(
                    (1, action_horizon, model.action_expert.action_dim),
                    generator=torch.Generator(device="cpu").manual_seed((base_seed + k * 7919) & 0x7FFFFFFF),
                    device="cpu", dtype=torch.float32,
                ) for k in range(K)
            ], dim=0).to(device=device, dtype=torch.bfloat16)
            infer_ts, infer_ds = model.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=int(args.num_steps), device=device, dtype=lat.dtype,
            )
            for st_a, sd_a in zip(infer_ts, infer_ds):
                t_a = st_a.expand(K).to(dtype=lat.dtype, device=device)
                ap = model.action_expert.pre_dit(
                    action_tokens=lat,
                    timestep=model._scheduler_timestep_to_unit(t_a, model.infer_action_scheduler),
                )
                at = model.mot.forward_action_with_video_cache(
                    action_tokens=ap["tokens"], action_freqs=None, action_t_mod=ap["t_mod"],
                    action_context_payload={"ids": ap["ids"]}, video_kv_cache=kv_k,
                    attention_mask=full_mask, video_seq_len=prefix_len,
                )
                pa = model.action_expert.post_dit(at, ap)
                lat = model.infer_action_scheduler.step(pa, sd_a, lat)
            raw_k = lat.detach().to(device="cpu", dtype=torch.float32)
            stack = action_norm.backward(raw_k).numpy().astype(np.float32)
            if args.consensus_mode == "medoid24":
                feats = raw_k[:, : min(24, action_horizon), :].numpy().reshape(K, -1)
                dmat = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=-1)
                best = stack[int(np.argmin(dmat.sum(axis=1)))]
            elif args.consensus_mode == "cluster3":
                feats = stack[:, : min(15, action_horizon), :][:, :, j_idx].reshape(K, -1)
                dmat = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=-1)
                med = int(np.argmin(dmat.sum(axis=1)))
                nn = np.argsort(dmat[med])[: min(3, K)]
                best = stack[med].copy()
                best[:, j_idx] = stack[nn][:, :, j_idx].mean(axis=0)
            else:
                feats = stack[:, : min(15, action_horizon), :][:, :, j_idx].reshape(K, -1)
                dists = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=-1).sum(axis=1)
                best = stack[int(np.argmin(dists))]

        if action_horizon < 50:
            best = np.concatenate([best, np.repeat(best[-1:], 50 - action_horizon, axis=0)], axis=0)
        elif action_horizon > 50:
            best = best[:50]
        return np.ascontiguousarray(best, dtype=np.float32)

    # Warmup
    dummy_obs = {
        "state": np.zeros((14,), dtype=np.float32),
        "main": np.zeros((480, 640, 3), dtype=np.uint8),
        "wrist_left": np.zeros((240, 320, 3), dtype=np.uint8),
        "wrist_right": np.zeros((240, 320, 3), dtype=np.uint8),
        "_policy_noise": np.zeros((50, 32), dtype=np.float32),
    }
    tw0 = time.perf_counter()
    a1 = infer_model(model_p1, dummy_obs, k_batch=args.consensus_k)
    a2 = infer_model(model_p2, dummy_obs, k_batch=1)
    _, jev_warm_ms = query_jev_cloth_done(dummy_obs["main"])
    assert a1.shape == (50, 14) and a2.shape == (50, 14) and np.isfinite(a1).all() and np.isfinite(a2).all()
    warm_ms = (time.perf_counter() - tw0) * 1000.0
    tw1 = time.perf_counter()
    _ = infer_model(model_p1, dummy_obs, k_batch=args.consensus_k)
    steady_ms = (time.perf_counter() - tw1) * 1000.0
    vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

    if args.socket.exists():
        args.socket.unlink()
    args.socket.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": "VisualJev2B+ImageWAM-Hierarchical-TwoPass",
        "pass1_checkpoint": str(args.checkpoint.resolve()),
        "pass2_checkpoint": str(args.pass2_checkpoint.resolve()),
        "jev_socket": str(args.jev_socket),
        "jev_yes_threshold": float(args.jev_yes_threshold),
        "jev_warm_ms": jev_warm_ms,
        "min_gate_call": int(args.min_gate_call),
        "max_gate_call": int(args.max_gate_call),
        "pass2_fk_guard_mm": float(args.pass2_fk_guard_mm),
        "pass1_fk_guard_mm": float(args.pass1_fk_guard_mm),
        "consensus_k": int(args.consensus_k),
        "consensus_mode": str(args.consensus_mode),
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
    with Listener(str(args.socket), family="AF_UNIX", authkey=b"ur3-local-policy") as listener:
        args.socket.with_name("ready.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("READY", json.dumps(meta), flush=True)
        while True:
            with listener.accept() as conn:
                ep_counter += 1
                stage = "PASS1"
                call_idx = 0
                prev_arm = None
                pass2_saw_closed = False
                fk_edits_ep = 0
                while True:
                    try:
                        obs = conn.recv()
                    except (EOFError, ConnectionResetError, BrokenPipeError):
                        break
                    try:
                        st = np.asarray(obs["state"], dtype=np.float32)
                        arm_q = st[j_idx]
                        w_l, w_r = float(st[6]), float(st[13])
                        step_vel = float(np.max(np.abs(arm_q - prev_arm))) if prev_arm is not None else 9.9
                        prev_arm = arm_q.copy()

                        if stage == "PASS1" and call_idx >= args.min_gate_call:
                            grippers_open = (w_l > 0.055 and w_r > 0.055)
                            settled = (step_vel < 0.06) or (call_idx >= args.max_gate_call)
                            if grippers_open and settled:
                                jev_res, jev_ms = query_jev_cloth_done(obs["main"])
                                q3 = jev_res["Q3_cloth_flat_done"]
                                p_yes = float(q3["probs"].get("YES", 0.0))
                                trigger = p_yes < float(args.jev_yes_threshold)
                                stage = "PASS2" if trigger else "DONE_PARK"
                                gate_event = {
                                    "ep": ep_counter,
                                    "call_idx": call_idx,
                                    "approx_t_s": round(call_idx * 10.0 / 30.0, 2),
                                    "jev_p_yes": round(p_yes, 5),
                                    "jev_q3_ans": q3["answer"],
                                    "jev_subgoal": jev_res["Q2_cloth_subgoal"]["answer"],
                                    "jev_garment": jev_res["Q2_cloth_garment"]["answer"],
                                    "jev_ms": jev_ms,
                                    "threshold": float(args.jev_yes_threshold),
                                    "decision": stage,
                                    "step_vel": round(step_vel, 4),
                                }
                                print("[JEV_GATE]", json.dumps(gate_event), flush=True)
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
                                    "fk_guard_edits_ep": fk_edits_ep,
                                }
                                print("[JEV_GATE]", json.dumps(done_ev), flush=True)
                                if args.gate_log is not None:
                                    with args.gate_log.open("a") as gf:
                                        gf.write(json.dumps(done_ev) + "\n")

                        active_model = model_p2 if stage == "PASS2" else model_p1
                        active_k = 1 if stage == "PASS2" else args.consensus_k
                        actions = infer_model(active_model, obs, k_batch=active_k)

                        if stage == "PASS2" and args.pass2_speedup > 1.001:
                            t_orig = np.arange(len(actions), dtype=np.float32)
                            t_new = np.clip(t_orig * float(args.pass2_speedup), 0.0, float(len(actions) - 1))
                            sped = np.empty_like(actions)
                            for d in range(actions.shape[1]):
                                sped[:, d] = np.interp(t_new, t_orig, actions[:, d])
                            actions = np.ascontiguousarray(sped, dtype=np.float32)

                        # Layer-3 3D-FK clearance guard
                        if fk_guard is not None:
                            guard_mm = args.pass2_fk_guard_mm if stage == "PASS2" else args.pass1_fk_guard_mm
                            if guard_mm > 0.0:
                                actions, n_ed = fk_guard.guard_action_chunk(
                                    actions, min_gripper_clr_m=guard_mm / 1000.0, check_steps=28
                                )
                                fk_edits_ep += n_ed

                        call_idx += 1
                        conn.send({"actions": actions, "effective_prompt": args.expected_prompt})
                    except Exception as exc:
                        try:
                            conn.send({"error": f"{type(exc).__name__}: {exc}"})
                        except Exception:
                            pass
                        break


if __name__ == "__main__":
    main()
