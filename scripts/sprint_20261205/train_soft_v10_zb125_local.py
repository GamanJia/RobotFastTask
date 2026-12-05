#!/usr/bin/env python3
"""Train Soft_V10_ZeroBrake125 (100% >=12.5mm articulated clearance, -136deg OverRoll) on Local GPU 1 or GPU 3."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path("/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff")
PROJECT = ROOT / "third_party/ImageWAM"
PY = ROOT / ".venvs/imagewam/bin/python"
STATS_PATH = Path("/data2/llj_imagewam_20261127/ag_soft_v10_zerobrake125/pretrained/soft_v4_dataset_stats.json")
DEFAULT_RESUME = Path("/data2/llj_imagewam_20261127/ag_soft_v10_zerobrake125/pretrained/Soft_V9_OverRoll_s2000.pt")

GPU_MAP = {
    1: ("GPU-92242dd2-a0bc-2676-f0c5-44aac0bf774f", "0-31", "29751"),
    3: ("GPU-6e509d56-bc09-22b6-f396-a4c39e16a908", "32-63", "29753"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-dataset", type=Path, required=True)
    ap.add_argument("--val-dataset", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--resume", type=Path, default=DEFAULT_RESUME)
    ap.add_argument("--gpu-id", type=int, choices=[1, 3], default=1)
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=10125)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    train_ds = args.train_dataset.resolve()
    val_ds = args.val_dataset.resolve()
    out_dir = args.output_dir.resolve()
    assert STATS_PATH.is_file(), f"Missing {STATS_PATH}"

    opts = [
        "task=ur3_soft_parcel_v8_pure_overroll500_r64_flux2_klein_4b_imagewam",
        f"data.train.dataset_dirs=[{train_ds}]",
        f"data.val.dataset_dirs=[{val_ds}]",
        "data.val.val_set_proportion=0.0",
        f"data.train.pretrained_norm_stats={STATS_PATH}",
        f"data.val.pretrained_norm_stats={STATS_PATH}",
        "data.train.instruction_column=subgoal_prompt",
        "data.val.instruction_column=subgoal_prompt",
        "data.train.qwen_text_cache_dir=/data2/llj_imagewam_20261127/caches/ur3_qwen3_cache_4b",
        "data.val.qwen_text_cache_dir=/data2/llj_imagewam_20261127/caches/ur3_qwen3_cache_4b",
        f"output_dir={out_dir}",
        f"resume={args.resume.resolve()}",
        "batch_size=4",
        "gradient_accumulation_steps=4",
        f"learning_rate={args.lr}",
        "weight_decay=1e-3",
        "warmup_steps=75",
        f"max_steps={args.max_steps}",
        f"seed={args.seed}",
        "log_every=25",
        "eval_every=500",
        "save_every=500",
        "eval_num_samples=8",
        "eval_num_inference_steps=10",
        "rank_timer_every=100",
        "model.loss.lambda_video=0.45",
        "model.loss.lambda_action=3.2",
        f"model.flux2_src_path={ROOT}/third_party/flux2",
        "model.flux2_model_path=/data2/llj_imagewam_20261127/checkpoints/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors",
        "model.ae_model_path=/data2/llj_imagewam_20261127/checkpoints/flux2_ae/ae.safetensors",
        "model.qwen3_model_spec=/data2/llj_imagewam_20261127/checkpoints/Qwen3-4B",
        f"wandb.name={out_dir.name}",
    ]

    env = dict(os.environ)
    env.update({
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "WANDB_MODE": "offline",
        "PYTHONPATH": f"{PROJECT}/src:{ROOT}/third_party/flux2/src:{ROOT}/third_party/flux2",
        "IMAGEWAM_MEM_TRIM_EVERY": "50",
        "IMAGEWAM_MEM_TRIM_GC": "1",
        "IMAGEWAM_EARLY_HORIZON_STEPS": "12",
        "IMAGEWAM_EARLY_HORIZON_WEIGHT": "1.5",
        "IMAGEWAM_GRIPPER_DIM_WEIGHT": "2.5",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "4",
    })

    if args.dry_run:
        cpu_env = dict(env, CUDA_VISIBLE_DEVICES="")
        res = subprocess.run([str(PY), "scripts/train.py", "--cfg", "job", "--resolve", *opts], cwd=PROJECT, env=cpu_env, capture_output=True, text=True, check=True)
        print("[DRY-RUN HYDRA RESOLVE OK] len=", len(res.stdout), "chars", flush=True)
        assert "instruction_column: subgoal_prompt" in res.stdout
        assert "val_set_proportion: 0.0" in res.stdout
        assert str(STATS_PATH) in res.stdout
        print("[DRY-RUN VERIFIED] Soft_V10_ZeroBrake125 config resolved cleanly!", flush=True)
        return

    assert (train_ds / "meta/info.json").is_file(), f"Missing {train_ds}/meta/info.json"
    assert (val_ds / "meta/info.json").is_file(), f"Missing {val_ds}/meta/info.json"
    assert args.resume.is_file(), f"Missing resume ckpt {args.resume}"

    gpu_uuid, cpus, port = GPU_MAP[args.gpu_id]
    ident, used = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu_id), "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip().split(", ")
    apps = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu_id), "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    if ident != gpu_uuid or int(used) >= 500 or apps:
        raise RuntimeError(f"ABORT Local GPU {args.gpu_id} occupied or mismatched! uuid={ident} mem={used} apps={apps}")

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "taskset", "-c", cpus,
        str(PY), "-m", "accelerate.commands.launch",
        "--config_file", "scripts/accelerate_configs/accelerate_zero1_ds.yaml",
        "--num_processes", "1",
        "--main_process_port", port,
        "scripts/train.py", *opts,
    ]
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    (out_dir / "launch.json").write_text(json.dumps({
        "argv": cmd,
        "gpu_id": args.gpu_id,
        "gpu_uuid": gpu_uuid,
        "train_dataset": str(train_ds),
        "val_dataset": str(val_ds),
        "resume": str(args.resume.resolve()),
    }, indent=2) + "\n")
    with (out_dir / "train.log").open("a") as f:
        subprocess.run(cmd, cwd=PROJECT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
