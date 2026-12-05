#!/usr/bin/env python3
"""Train R38 Dual-Domain (L40+A40) Balanced Gold-RFT on Local GPU 1 (A40, NUMA 0)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path("/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff")
PROJECT = ROOT / "third_party/ImageWAM"
PY = ROOT / ".venvs/imagewam/bin/python"
UNIFIED = Path("/data1/zw/robotics/llj/data/cloth_unified_v1")
REPLAY_DIR = UNIFIED / "train"
REPLAY_FILTERS = [
    UNIFIED / "manifests/filter_pure400_400.json",
    UNIFIED / "manifests/filter_outer_edge_701_all.json",
]
DEFAULT_CKPT = Path("/data2/llj_imagewam_20261127/soups_20261202/soup_3way_R29s2000_25_R21s2000_25_champ_50.pt")
LOCAL_GPU1_UUID = "GPU-92242dd2-a0bc-2676-f0c5-44aac0bf774f"


def count_filter_frames(p: Path) -> int:
    d = json.loads(p.read_text())
    return sum(b - a for spans in d["episodes"].values() for a, b in spans)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold-dataset", type=Path, required=True)
    ap.add_argument("--gold-nonidle", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--resume", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--gold-fraction", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=7.0e-6)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=3840)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gold_ds = args.gold_dataset.resolve()
    gold_ni = args.gold_nonidle.resolve()
    out_dir = args.output_dir.resolve()
    assert (gold_ds / "meta/info.json").is_file(), f"Missing {gold_ds}/meta/info.json"
    info = json.loads((gold_ds / "meta/info.json").read_text())
    assert info["features"].get("subgoal_prompt") == {"dtype": "string", "shape": [1], "names": None}, "subgoal_prompt missing!"

    c_pure400 = count_filter_frames(REPLAY_FILTERS[0])
    c_all701 = count_filter_frames(REPLAY_FILTERS[1])
    c_gold = count_filter_frames(gold_ni)
    assert c_pure400 > 0 and c_all701 > 0 and c_gold > 0
    replay_total = c_pure400 + c_all701
    target_ratio = args.gold_fraction / max(1e-6, 1.0 - args.gold_fraction)
    repeat = max(1, round(replay_total * target_ratio / c_gold))
    actual_gold_frac = (repeat * c_gold) / (replay_total + repeat * c_gold)
    print(
        f"[MIXTURE] pure400={c_pure400} all701={c_all701} gold={c_gold} repeat={repeat} -> actual_gold_frac={actual_gold_frac:.3f}",
        flush=True,
    )

    dirs = [str(REPLAY_DIR), str(REPLAY_DIR)] + [str(gold_ds)] * repeat
    filters = [str(REPLAY_FILTERS[0]), str(REPLAY_FILTERS[1])] + [str(gold_ni)] * repeat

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
        "warmup_steps=75",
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
        "IMAGEWAM_GRIPPER_DIM_WEIGHT": "1.5",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "4",
    })

    if args.dry_run:
        cpu_env = dict(env, CUDA_VISIBLE_DEVICES="")
        res = subprocess.run([str(PY), "scripts/train.py", "--cfg", "job", "--resolve", *opts], cwd=PROJECT, env=cpu_env, capture_output=True, text=True, check=True)
        print("[DRY-RUN HYDRA RESOLVE OK] len=", len(res.stdout), "chars", flush=True)
        assert "instruction_column: subgoal_prompt" in res.stdout
        assert str(gold_ds) in res.stdout
        print("[DRY-RUN VERIFIED] instruction_column=subgoal_prompt and gold dataset resolved!", flush=True)
        return

    # Strict Local GPU 1 idle check before training
    ident, used = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip().split(", ")
    apps = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    if ident != LOCAL_GPU1_UUID or int(used) >= 500 or apps:
        raise RuntimeError(f"ABORT Local GPU 1 occupied or mismatched! uuid={ident} mem={used} apps={apps}")

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "taskset", "-c", "0-31",
        str(PY), "-m", "accelerate.commands.launch",
        "--config_file", "scripts/accelerate_configs/accelerate_zero1_ds.yaml",
        "--num_processes", "1",
        "--main_process_port", "29741",
        "scripts/train.py", *opts,
    ]
    env["CUDA_VISIBLE_DEVICES"] = LOCAL_GPU1_UUID
    (out_dir / "launch.json").write_text(json.dumps({
        "argv": cmd,
        "gpu_uuid": LOCAL_GPU1_UUID,
        "actual_gold_frac": round(actual_gold_frac, 4),
        "counts": {"pure400": c_pure400, "all701": c_all701, "gold": c_gold, "repeat": repeat},
    }, indent=2) + "\n")
    with (out_dir / "train.log").open("a") as f:
        subprocess.run(cmd, cwd=PROJECT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
