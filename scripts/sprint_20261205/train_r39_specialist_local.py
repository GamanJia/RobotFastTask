#!/usr/bin/env python3
"""Train Dedicated SHORT or LONG Specialist R39 Gold-RFT on Local GPU 1 (NUMA 0) or GPU 3 (NUMA 1)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path("/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff")
PROJECT = ROOT / "third_party/ImageWAM"
PY = ROOT / ".venvs/imagewam/bin/python"
UNIFIED = Path("/data1/zw/robotics/llj/data/cloth_unified_v1")
REPLAY_DIR = UNIFIED / "train"

GPU_MAP = {
    "1": {"uuid": "GPU-92242dd2-a0bc-2676-f0c5-44aac0bf774f", "cpus": "0-31", "port": "29741"},
    "3": {"uuid": "GPU-6e509d56-bc09-22b6-f396-a4c39e16a908", "cpus": "32-63", "port": "29743"},
}

REPLAY_MAP = {
    "short": [
        UNIFIED / "manifests/filter_pure400_short.json",
        UNIFIED / "manifests/filter_outer_edge_701_short.json",
    ],
    "long": [
        UNIFIED / "manifests/filter_pure400_long.json",
        UNIFIED / "manifests/filter_outer_edge_701_long.json",
    ],
}


def count_filter_frames(p: Path) -> int:
    d = json.loads(p.read_text())
    return sum(b - a for spans in d["episodes"].values() for a, b in spans)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--specialist", choices=("short", "long"), required=True)
    ap.add_argument("--gpu-id", choices=("1", "3"), required=True)
    ap.add_argument("--gold-dataset", type=Path, required=True)
    ap.add_argument("--gold-nonidle", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--resume", type=Path, required=True)
    ap.add_argument("--gold-fraction", type=float, default=0.30)
    ap.add_argument("--lr", type=float, default=5.5e-6)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=3901)
    ap.add_argument("--gripper-dim-w", type=float, default=1.8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gold_ds = args.gold_dataset.resolve()
    gold_ni = args.gold_nonidle.resolve()
    out_dir = args.output_dir.resolve()
    replay_filters = REPLAY_MAP[args.specialist]
    gcfg = GPU_MAP[args.gpu_id]

    info = json.loads((gold_ds / "meta/info.json").read_text())
    assert info["features"].get("subgoal_prompt") == {"dtype": "string", "shape": [1], "names": None}, "subgoal_prompt missing!"

    c_r1 = count_filter_frames(replay_filters[0])
    c_r2 = count_filter_frames(replay_filters[1])
    c_gold = count_filter_frames(gold_ni)
    replay_total = c_r1 + c_r2
    target_ratio = args.gold_fraction / max(1e-6, 1.0 - args.gold_fraction)
    repeat = max(1, round(replay_total * target_ratio / c_gold))
    actual_gold_frac = (repeat * c_gold) / (replay_total + repeat * c_gold)
    print(
        f"[{args.specialist.upper()} MIXTURE] r1={c_r1} r2={c_r2} gold={c_gold} repeat={repeat} -> actual_gold_frac={actual_gold_frac:.3f}",
        flush=True,
    )

    dirs = [str(REPLAY_DIR), str(REPLAY_DIR)] + [str(gold_ds)] * repeat
    filters = [str(replay_filters[0]), str(replay_filters[1])] + [str(gold_ni)] * repeat

    opts = [
        "task=ur3_R37_Elite90Plus_From3way_PhotoRob_r64_flux2_klein_4b_imagewam",
        "data.train.dataset_dirs=[" + ",".join(dirs) + "]",
        "data.train.nonidle_filter_path=[" + ",".join(filters) + "]",
        f"output_dir={out_dir}",
        f"resume={args.resume.resolve()}",
        "batch_size=4",
        "gradient_accumulation_steps=4",
        f"learning_rate={args.lr}",
        "weight_decay=1e-2",
        "warmup_steps=60",
        f"max_steps={args.max_steps}",
        f"seed={args.seed}",
        "log_every=25",
        "eval_every=500",
        "save_every=500",
        "eval_num_samples=8",
        "eval_num_inference_steps=10",
        "rank_timer_every=100",
        "model.loss.lambda_video=0.25",
        "model.loss.lambda_action=4.0",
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
        "IMAGEWAM_GRIPPER_DIM_WEIGHT": str(args.gripper_dim_w),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "4",
    })

    if args.dry_run:
        cpu_env = dict(env, CUDA_VISIBLE_DEVICES="")
        res = subprocess.run([str(PY), "scripts/train.py", "--cfg", "job", "--resolve", *opts], cwd=PROJECT, env=cpu_env, capture_output=True, text=True, check=True)
        assert "instruction_column: subgoal_prompt" in res.stdout
        print(f"[DRY-RUN OK] {args.specialist} GPU {args.gpu_id}", flush=True)
        return

    ident, used = subprocess.check_output(
        ["nvidia-smi", "-i", args.gpu_id, "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip().split(", ")
    apps = subprocess.check_output(
        ["nvidia-smi", "-i", args.gpu_id, "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    if ident != gcfg["uuid"] or int(used) >= 500 or apps:
        raise RuntimeError(f"ABORT Local GPU {args.gpu_id} occupied or mismatched! uuid={ident} mem={used} apps={apps}")

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "taskset", "-c", gcfg["cpus"],
        str(PY), "-m", "accelerate.commands.launch",
        "--config_file", "scripts/accelerate_configs/accelerate_zero1_ds.yaml",
        "--num_processes", "1",
        "--main_process_port", gcfg["port"],
        "scripts/train.py", *opts,
    ]
    env["CUDA_VISIBLE_DEVICES"] = gcfg["uuid"]
    (out_dir / "launch.json").write_text(json.dumps({
        "specialist": args.specialist,
        "gpu_id": args.gpu_id,
        "gpu_uuid": gcfg["uuid"],
        "argv": cmd,
        "actual_gold_frac": round(actual_gold_frac, 4),
        "counts": {"r1": c_r1, "r2": c_r2, "gold": c_gold, "repeat": repeat},
    }, indent=2) + "\n")
    with (out_dir / "train.log").open("a") as f:
        subprocess.run(cmd, cwd=PROJECT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
