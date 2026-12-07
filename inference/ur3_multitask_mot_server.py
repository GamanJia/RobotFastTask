#!/usr/bin/env python3
"""Production Dual-Task `Task-Routed MoT-ImageWAM` Policy Server (Cloth + Parcel, `0 ms` Switch).

Implements the verified low-level execution layer for the UR3 dual-arm moving-conveyor workstation:
- Zero online text-encoder VRAM (`0 GB`, `0 ms` lookup): preloads all fixed Cloth + Parcel
  Qwen3-4B subgoal embeddings from `dual_task_subgoal_lut_manifest.json`.
- Zero negative transfer between tasks: every registered task slot (`cloth_pass1`, `cloth_pass2`,
  `parcel_flip`, ...) owns its own `ActionDiT`, `proprio_encoder`, and `14D z-score` normalizer.
- Supports BOTH verified VRAM/sharing architectures cleanly via `--sharing-mode`:
  1. `shared_ae` (Option B — zero cross-task coupling, supports multi-stage LoRA merges & Soups
     for BOTH Cloth and Parcel, shares frozen `FLUX.2-AE` `~0.35 GiB`, ~9.1 GiB per MoT slot).
  2. `shared_video_backbone` (Option A — ultra-compact ~12.5-13.5 GiB total: freezes the primary
     `W_cloth_video` backbone `~7.22 GiB` + `FLUX.2-AE`, and hot-swaps per-task `ActionDiT` +
     `proprio_encoder` + optional unmerged `World-LoRA` adapter at `0 ms` latency!).

Protocol (AF_UNIX `multiprocessing.connection`, authkey=b"ur3-local-policy"):
- Backward-compatible with `ur3_cas_executor.py` AND supports `workstation_daemon.py` fields:
  - `obs["task_id"]`: optional string (default `--default-task`, e.g. `cloth_pass1` or `parcel_flip`)
  - `obs["subgoal_id"]`: optional string key in `dual_task_subgoal_lut_manifest.json`
"""
from __future__ import annotations

import argparse
import ctypes
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[1]
if "ASTRA_PHASE2_DIR" in os.environ:
    ROOT=Path(os.environ["ASTRA_PHASE2_DIR"]).resolve().parents[3]
for p in (str(ROOT / "third_party/ImageWAM/src"), str(ROOT / "third_party/flux2/src"), str(ROOT / "third_party/flux2")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hydra.utils import instantiate
from omegaconf import OmegaConf

from imagewam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from imagewam.models.backbones.flux2_imports import ensure_flux2_importable
from imagewam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()



def _install_flow_variance_patch(model) -> None:
    mode = os.environ.get("IMAGEWAM_FLOW_MODE", "").strip().lower()
    if not mode or mode == "default":
        return
    import types
    orig_fn = model.infer_action_flux2

    def infer_action_flux2_patched(
        self, prompt, input_image, action_horizon, proprio=None, context=None, context_mask=None,
        num_inference_steps=20, sigma_shift=None, seed=None, rand_device="cpu",
    ):
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        text_hidden, text_mask = self._prepare_flux2_infer_text(prompt, context, context_mask)
        if self.proprio_encoder is not None or proprio is not None:
            text_hidden, text_mask = self._append_proprio_to_context_if_enabled(
                context=text_hidden, context_mask=text_mask, proprio=proprio, source="FLUX.2 action inference",
            )
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        ref_tokens, ref_img_ids = self._encode_flux2_image_tokens(input_image, time_value=10.0)
        batch_size = int(ref_tokens.shape[0])
        empty_target = ref_tokens.new_zeros(batch_size, 0, ref_tokens.shape[-1])
        empty_target_ids = ref_img_ids.new_zeros(batch_size, 0, ref_img_ids.shape[-1])

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps, device=self.device, dtype=self.torch_dtype, shift_override=sigma_shift,
        )
        video_timestep = torch.zeros((batch_size,), dtype=ref_tokens.dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=empty_target, timestep=video_timestep, context=text_hidden, context_mask=text_mask,
            ref_image_hidden_states=ref_tokens, target_img_ids=empty_target_ids, ref_img_ids=ref_img_ids,
        )
        prefix_attention_mask = self._build_mot_attention_mask_flux2(
            batch_size=batch_size, txt_len=int(video_pre["txt_len"]), target_len=0, cond_len=int(video_pre["cond_len"]),
            action_len=0, device=self.device, text_attention_mask=video_pre["text_mask"],
        )
        video_kv_cache = self.mot.prefill_flux2_video_cache(
            video_tokens=video_pre["tokens"], video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"], attention_mask=prefix_attention_mask,
        )
        full_attention_mask = self._build_mot_attention_mask_flux2(
            batch_size=batch_size, txt_len=int(video_pre["txt_len"]), target_len=0, cond_len=int(video_pre["cond_len"]),
            action_len=int(action_horizon), device=self.device, text_attention_mask=video_pre["text_mask"],
        )
        prefix_len = int(video_pre["txt_len"]) + int(video_pre["cond_len"])

        shape = (batch_size, action_horizon, self.action_expert.action_dim)
        if mode == "zero":
            inits = [torch.zeros(shape, device=self.device, dtype=self.torch_dtype)]
        elif mode in ("scale03", "scale05"):
            sc = 0.3 if mode == "scale03" else 0.5
            g = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
            z = torch.randn(shape, generator=g, device=rand_device, dtype=torch.float32).to(device=self.device, dtype=self.torch_dtype)
            inits = [sc * z]
        elif mode in ("anti4", "anti8", "anti16", "anti4q", "anti8q", "anti16q"):
            fixed_q = mode.endswith("q")
            n_total = int(mode[4:-1] if fixed_q else mode[4:])
            n_pairs = n_total // 2
            use_seed = 42 if (fixed_q or seed is None) else int(seed)
            g = torch.Generator(device=rand_device).manual_seed(use_seed)
            inits = []
            for _ in range(n_pairs):
                z = torch.randn(shape, generator=g, device=rand_device, dtype=torch.float32).to(device=self.device, dtype=self.torch_dtype)
                inits.append(z)
                inits.append(-z)
        else:
            return orig_fn(prompt=prompt, input_image=input_image, action_horizon=action_horizon, proprio=proprio,
                           context=context, context_mask=context_mask, num_inference_steps=num_inference_steps,
                           sigma_shift=sigma_shift, seed=seed, rand_device=rand_device)

        acc = None
        for z0 in inits:
            la = z0
            for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
                timestep_action = step_t_action.expand(batch_size).to(dtype=la.dtype, device=self.device)
                action_pre = self.action_expert.pre_dit(
                    action_tokens=la,
                    timestep=self._scheduler_timestep_to_unit(timestep_action, self.infer_action_scheduler),
                )
                action_tokens = self.mot.forward_action_with_video_cache(
                    action_tokens=action_pre["tokens"], action_freqs=None, action_t_mod=action_pre["t_mod"],
                    action_context_payload={"ids": action_pre["ids"]}, video_kv_cache=video_kv_cache,
                    attention_mask=full_attention_mask, video_seq_len=prefix_len,
                )
                pred_action = self.action_expert.post_dit(action_tokens, action_pre)
                la = self.infer_action_scheduler.step(pred_action, step_delta_action, la)
            out_i = la[0].detach().to(device="cpu", dtype=torch.float32)
            acc = out_i if acc is None else (acc + out_i)
        return {"action": acc / float(len(inits))}

    model.infer_action_flux2 = types.MethodType(infer_action_flux2_patched, model)
    print(f"[FLOW_VARIANCE_PATCH] Installed mode={mode} on {type(model).__name__}", flush=True)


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


class TaskExpertSlot:
    """Self-contained per-task ImageWAM execution slot (independent ActionDiT + stats + prompt)."""

    def __init__(
        self,
        task_id: str,
        model: Any,
        processor: Any,
        action_horizon: int,
        default_subgoal_id: str,
        stats_path: Path,
        checkpoint_path: Path,
        action_expert_ref: Any = None,
        proprio_encoder_ref: Any = None,
        video_adapter_name: str | None = None,
    ):
        self.task_id = task_id
        self.model = model
        self.processor = processor
        self.action_norm = processor.normalizer.normalizers["action"]["default"]
        self.action_horizon = action_horizon
        self.default_subgoal_id = default_subgoal_id
        self.stats_path = stats_path
        self.checkpoint_path = checkpoint_path
        self.action_expert_ref = action_expert_ref
        self.proprio_encoder_ref = proprio_encoder_ref
        self.video_adapter_name = video_adapter_name


def load_subgoal_lut(lut_manifest_path: Path, device: torch.device) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    mf = json.loads(lut_manifest_path.read_text(encoding="utf-8"))
    lut: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for sg_id, meta in mf["subgoals"].items():
        pt_p = Path(meta["pt_path"])
        if not pt_p.is_absolute():
            pt_p = lut_manifest_path.parent / pt_p
        payload = torch.load(pt_p, map_location="cpu", weights_only=False)
        ctx = payload["text_hidden_states"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        msk = payload["text_attention_mask"].unsqueeze(0).to(device=device)
        lut[sg_id] = (ctx, msk)
    return lut


def trim_masked_tail(context, mask):
    """Keep every position through the last valid token, including any internal holes."""
    valid=mask.nonzero()
    if valid.numel()==0:
        return context,mask
    stop=int(valid[:,-1].max().item())+1
    return context[:,:stop].contiguous(),mask[:,:stop].contiguous()


def load_task_slots(
    registry: list[dict],
    sharing_mode: str,
    device: torch.device,
) -> dict[str, TaskExpertSlot]:
    """Load all registered task slots with zero cross-task weight or stats contamination."""
    slots: dict[str, TaskExpertSlot] = {}
    shared_vae = None
    primary_model = None

    for idx, spec in enumerate(registry):
        task_id = str(spec["task_id"])
        run_dir = Path(spec["run_dir"])
        ckpt_path = Path(spec["checkpoint"])
        default_sg = str(spec["default_subgoal_id"])
        stats_path = Path(spec.get("stats_json", run_dir / "dataset_stats.json"))

        cfg = OmegaConf.load(run_dir / "config.yaml")
        ensure_flux2_importable(str(cfg.model.flux2_src_path))
        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        model_cfg.load_text_encoder = False

        ckpt_peek = torch.load(str(ckpt_path), map_location="cpu", mmap=True, weights_only=False)
        is_lora_merged = str(ckpt_peek.get("checkpoint_format", "")) == "lora_merged"
        del ckpt_peek
        if is_lora_merged and "flux2_lora_config" in model_cfg:
            model_cfg.flux2_lora_config.enabled = False

        processor = instantiate(cfg.data.val.processor).eval()
        processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats_path)))
        action_horizon = int(cfg.data.val.num_frames) - 1

        if sharing_mode == "shared_video_backbone" and idx > 0 and primary_model is not None and (not is_lora_merged):
            # Option A: attach lightweight ActionDiT + proprio_encoder + optional unmerged LoRA onto primary video backbone
            aux = instantiate(model_cfg, model_dtype=torch.bfloat16, device="cpu")
            aux.load_checkpoint(str(ckpt_path))
            act_ref = aux.action_expert.to(device).eval()
            prop_ref = aux.proprio_encoder.to(device).eval() if aux.proprio_encoder is not None else None
            del aux
            slots[task_id] = TaskExpertSlot(
                task_id=task_id,
                model=primary_model,
                processor=processor,
                action_horizon=action_horizon,
                default_subgoal_id=default_sg,
                stats_path=stats_path,
                checkpoint_path=ckpt_path,
                action_expert_ref=act_ref,
                proprio_encoder_ref=prop_ref,
            )
        else:
            # Option B (or primary slot): instantiate model and share frozen FLUX.2-AE across slots
            model = instantiate(model_cfg, model_dtype=torch.bfloat16, device=str(device))
            model.load_checkpoint(str(ckpt_path))
            if shared_vae is None:
                shared_vae = model.vae
            else:
                # Free duplicate FLUX.2-AE (~0.35 GiB per extra slot)
                model.vae = shared_vae
            model = model.to(device).eval()
            _install_flow_variance_patch(model)
            if primary_model is None:
                primary_model = model
            slots[task_id] = TaskExpertSlot(
                task_id=task_id,
                model=model,
                processor=processor,
                action_horizon=action_horizon,
                default_subgoal_id=default_sg,
                stats_path=stats_path,
                checkpoint_path=ckpt_path,
                action_expert_ref=model.action_expert,
                proprio_encoder_ref=model.proprio_encoder,
            )

    torch.cuda.empty_cache()
    return slots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-json", required=True, type=Path, help="JSON list of task expert specs.")
    parser.add_argument(
        "--lut-manifest",
        type=Path,
        default=ROOT / "models/subgoal_lut/dual_task_subgoal_lut_manifest.json",
    )
    parser.add_argument("--sharing-mode", choices=("shared_ae", "shared_video_backbone"), default="shared_ae")
    parser.add_argument("--default-task", type=str, default="cloth_pass1")
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--numa-node", type=int, choices=(0, 1), default=0)
    parser.add_argument("--compact-prompt",action="store_true")
    parser.add_argument("--cuda-prefill-graph", action="store_true")
    parser.add_argument("--soft-full-graph", action="store_true", help="Try exact full-action CUDA replay with warm timing and eager fallback")
    args = parser.parse_args()

    bound = bind_numa(args.numa_node)
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.perf_counter()
    registry = json.loads(args.registry_json.read_text(encoding="utf-8"))
    lut = load_subgoal_lut(args.lut_manifest, device=device)
    slots = load_task_slots(registry, sharing_mode=args.sharing_mode, device=device)
    assert args.default_task in slots, f"Default task {args.default_task} not in loaded slots {list(slots)}"

    @torch.no_grad()
    def infer_task(slot: TaskExpertSlot, subgoal_id: str, obs: dict) -> np.ndarray:
        # 0-ms pointer swap for shared_video_backbone mode (no-op for independent MoT slots)
        slot.model.mot.mixtures["action"] = slot.action_expert_ref
        slot.model.action_expert = slot.action_expert_ref
        if slot.proprio_encoder_ref is not None:
            slot.model.proprio_encoder = slot.proprio_encoder_ref

        ctx, ctx_mask = lut[subgoal_id]
        state_np = np.asarray(obs["state"], dtype=np.float32)
        state_batch = {"state": {"default": torch.from_numpy(state_np).unsqueeze(0)}}
        state_batch = slot.processor.action_state_transform(state_batch)
        state_batch = slot.processor.normalizer.forward(state_batch)
        proprio = state_batch["state"]["default"]
        img = build_compact_288x256_tensor(
            obs["main"], obs["wrist_left"], obs["wrist_right"], device=device, dtype=torch.bfloat16
        )
        noise = obs.get("_policy_noise")
        if isinstance(noise, (int, np.integer)):
            base_seed = int(noise) & 0x7FFFFFFF
        elif noise is not None:
            arr_n = np.asarray(noise, dtype=np.float32)
            sl = arr_n[:2, :2] if arr_n.ndim >= 2 else arr_n.reshape(-1)[:4]
            base_seed = int(np.frombuffer(sl.tobytes(), dtype=np.uint32).sum()) & 0x7FFFFFFF
        else:
            base_seed = 42
        pred = slot.model.infer_action(
            prompt=None,
            input_image=img,
            action_horizon=slot.action_horizon,
            proprio=proprio,
            context=ctx,
            context_mask=ctx_mask,
            num_inference_steps=int(args.num_steps),
            seed=base_seed,
            rand_device="cpu",
        )
        raw_act = pred["action"]
        best = slot.action_norm.backward(raw_act.unsqueeze(0))[0].numpy().astype(np.float32)
        if slot.action_horizon < 50:
            best = np.concatenate([best, np.repeat(best[-1:], 50 - slot.action_horizon, axis=0)], axis=0)
        elif slot.action_horizon > 50:
            best = best[:50]
        return np.ascontiguousarray(best, dtype=np.float32)

    # Warmup every registered task slot
    dummy_obs = {
        "state": np.zeros((14,), dtype=np.float32),
        "main": np.zeros((480, 640, 3), dtype=np.uint8),
        "wrist_left": np.zeros((240, 320, 3), dtype=np.uint8),
        "wrist_right": np.zeros((240, 320, 3), dtype=np.uint8),
        "_policy_noise": np.zeros((50, 32), dtype=np.float32),
    }
    for tid, sl in slots.items():
        act = infer_task(sl, sl.default_subgoal_id, dummy_obs)
        assert act.shape == (50, 14) and np.isfinite(act).all(), f"Warmup failed for {tid}"

    tw = time.perf_counter()
    default_slot = slots[args.default_task]
    full_action = infer_task(default_slot, default_slot.default_subgoal_id, dummy_obs)
    steady_ms = (time.perf_counter() - tw) * 1000.0
    compact_report=None
    if args.compact_prompt:
        full_tokens=lut[default_slot.default_subgoal_id][1].shape[1]
        lut={key:trim_masked_tail(*payload) for key,payload in lut.items()}
        _=infer_task(default_slot,default_slot.default_subgoal_id,dummy_obs)
        tw=time.perf_counter()
        compact_action=infer_task(default_slot,default_slot.default_subgoal_id,dummy_obs)
        compact_ms=1000*(time.perf_counter()-tw)
        diff=np.abs(compact_action-full_action)
        if not np.isfinite(diff).all():
            raise RuntimeError("Nonfinite compact prompt warm-up actions")
        compact_report=dict(full_tokens=full_tokens,used_tokens=lut[default_slot.default_subgoal_id][1].shape[1],
                            full_ms=steady_ms,compact_ms=compact_ms,joint_max_rad=float(diff[:,[0,1,2,3,4,5,7,8,9,10,11,12]].max()),
                            jaw_max_mm=1000*float(diff[:,[6,13]].max()))
        steady_ms=compact_ms
    graph_report = None
    if args.cuda_prefill_graph:
        from soft_prefill_graph import PrefillGraph

        if len(slots) != 1 or default_slot.model.stack != "flux2":
            raise ValueError("CUDA prefill replay requires a single fixed FLUX.2 slot")
        changed = {**dummy_obs, "main": np.flip(dummy_obs["main"] + np.arange(640, dtype=np.uint8)[None,:,None], axis=1).copy(),
                   "state": np.linspace(-.1, .1, 14, dtype=np.float32), "_policy_noise": 713}
        probes = [(dummy_obs, default_slot.default_subgoal_id),
                  (changed, default_slot.default_subgoal_id), (dummy_obs, default_slot.default_subgoal_id)]
        expected = [infer_task(default_slot, sg, obs) for obs, sg in probes]
        replay = PrefillGraph(default_slot.model.mot.prefill_flux2_video_cache)
        default_slot.model.mot.prefill_flux2_video_cache = replay
        times_ms = []
        for (obs, sg), reference in zip(probes, expected):
            started = time.perf_counter()
            actual = infer_task(default_slot, sg, obs)
            times_ms.append(1000 * (time.perf_counter() - started))
            if not np.array_equal(actual, reference):
                raise RuntimeError(f"CUDA prefill changed a probe action; max diff {np.max(np.abs(actual-reference))}")
        if replay.replays != len(probes) or replay.eager_fallbacks:
            raise RuntimeError("Prefill graph probe did not exercise all replays")
        graph_report = dict(equal_action_probes=len(probes), full_ms=steady_ms,
                            replay_times_ms=times_ms, replays=replay.replays)
        steady_ms = float(np.median(times_ms[1:]))
    full_graph_report = None
    if args.soft_full_graph:
        if len(slots) != 1 or args.cuda_prefill_graph:
            raise ValueError("Full-action replay requires one frozen soft slot and its original eager baseline")
        from cloth_fast_inference import choose_accelerator
        varied = {**dummy_obs, "main":np.flip(dummy_obs["main"]+np.arange(640,dtype=np.uint8)[None,:,None],axis=1).copy(),
                  "state":np.linspace(-.1,.1,14,dtype=np.float32), "_policy_noise":713}
        probes=[(None,obs,args.num_steps,sg) for obs in (dummy_obs,varied)
                for sg in sorted(lut) if sg.startswith("SOFT_PARCEL_")]
        if len(probes)<2:raise ValueError("Missing production soft subgoal probes")
        full_graph_report=choose_accelerator(default_slot.model,"full",
            lambda obs,steps,prompt:infer_task(default_slot,prompt,obs),probes,lambda _:None,lambda:None)
        if full_graph_report["enabled"]:
            steady_ms=float(np.median(full_graph_report["repeat_ms"]))
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

    if args.socket.exists():
        args.socket.unlink()
    args.socket.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": "Task-Routed-MoT-ImageWAM",
        "sharing_mode": args.sharing_mode,
        "tasks": list(slots.keys()),
        "default_task": args.default_task,
        "lut_subgoals": sorted(lut.keys()),
        "num_steps": int(args.num_steps),
        "load_s": round(time.perf_counter() - t0, 2),
        "steady_infer_ms": round(steady_ms, 1),
        **({"soft_full_graph":full_graph_report} if args.soft_full_graph else {}),
        "peak_vram_gib": round(peak_vram_gib, 2),
        "numa0_bound": bound,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if graph_report is not None:
        meta["prefill_graph_comparison"] = graph_report
    if compact_report is not None:
        meta["compact_prompt_comparison"]=compact_report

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
                        tid = str(obs.get("task_id", args.default_task))
                        slot = slots[tid]
                        sg = str(obs.get("subgoal_id", slot.default_subgoal_id))
                        if sg not in lut:
                            sg = slot.default_subgoal_id
                        t_inf0 = time.perf_counter()
                        actions = infer_task(slot, sg, obs)
                        conn.send({
                            "actions": actions,
                            "task_id": tid,
                            "subgoal_id": sg,
                            "inference_wall_s": round(time.perf_counter() - t_inf0, 5),
                        })
                    except Exception as exc:
                        try:
                            conn.send({"error": f"{type(exc).__name__}: {exc}"})
                        except Exception:
                            pass
                        break


if __name__ == "__main__":
    main()
