#!/usr/bin/env python3
"""Collect Soft_V10_ZeroBrake125 (100% >=12.5mm articulated clearance, 0 brakes, -136deg OverRoll) on Local GPU 1 or GPU 3."""
from __future__ import annotations
import argparse, json, os, subprocess, time
from pathlib import Path
import numpy as np

GPU_MAP = {
    "1": ("GPU-92242dd2-a0bc-2676-f0c5-44aac0bf774f", "16-31", "_kit_g1"),
    "3": ("GPU-6e509d56-bc09-22b6-f396-a4c39e16a908", "48-63", "_kit_g3"),
}
ROOT = Path("/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff")
ISAAC_PY = str(ROOT / ".venvs/isaac61/bin/python")
ENV_SCRIPT = "/data1/zw/robotics/llj/ur3_conveyor_soft_parcel/src/soft_parcel_env.py"
FFMPEG_BIN = str(ROOT / ".venvs/imagewam/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")
OUT_ROOT = Path("/data2/llj_imagewam_20261127/ag_soft_v10_zerobrake125/full420")

THIN5 = ["bubble_white_flat", "bubble_kraft_m", "poly_pink_s", "poly_yellow_s", "poly_teal_m"]
THICK5 = ["poly_black_m", "poly_blue_m", "poly_grey_l", "poly_white_m", "poly_white_plump"]

CONFIGS = {
    "batch1_thin5": (
        THIN5,
        220,
        2026127001,
        2026127000,
        {
            "min_tcp_z_above_belt_m": 0.0312,
            "grasp_end_frac_L": 0.05,
            "w_grip_L_m": 0.000,
            "right_flip_roll_deg": -136.0,
            "place_tcp_z_above_belt_m": 0.066,
            "place_x_m": -0.02,
            "place_y_m": 0.376,
        },
    ),
    "batch2_thick5": (
        THICK5,
        200,
        2026127501,
        2026127500,
        {
            "min_tcp_z_above_belt_m": 0.0315,
            "grasp_end_frac_L": 0.06,
            "w_grip_L_m": 0.000,
            "right_flip_roll_deg": -136.0,
            "place_tcp_z_above_belt_m": 0.066,
            "place_x_m": -0.02,
            "place_y_m": 0.376,
        },
    ),
}


def check_gpu_idle(gpu_id: str, uuid: str) -> None:
    ident, mem = subprocess.check_output(
        ["nvidia-smi", "-i", gpu_id, "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip().split(", ")
    apps = subprocess.check_output(
        ["nvidia-smi", "-i", gpu_id, "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    if ident != uuid or int(mem) >= 500 or apps:
        raise RuntimeError(f"ABORT Local GPU {gpu_id} occupied/mismatched: uuid={ident} mem={mem} apps={apps}")
    print(f"[local gpu{gpu_id}] Idle verified (mem={mem} MiB, apps=0).", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", choices=tuple(CONFIGS.keys()), required=True)
    ap.add_argument("--gpu-id", choices=("1", "3"), required=True)
    args = ap.parse_args()

    gpu_uuid, cpus, kit_name = GPU_MAP[args.gpu_id]
    check_gpu_idle(args.gpu_id, gpu_uuid)

    pouches, count, seed_start, rng_seed, cfg = CONFIGS[args.batch]
    bdir = OUT_ROOT / args.batch
    raw = bdir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    kit_root = Path("/data2/llj_imagewam_20261127/ag_soft_v10_zerobrake125") / kit_name
    kit_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(rng_seed)
    eps = []
    for i in range(count):
        pid = pouches[i % len(pouches)]
        seed = seed_start + i
        name = f"ep_{seed}_{pid}_down"
        eps.append({
            "episode_name": name,
            "out": str(raw / name),
            "seed": int(seed),
            "pouch_id": pid,
            "asset_split": "seen",
            "face_init": "down",
            "yaw_deg": round(float(rng.uniform(0.0, 360.0)), 2),
            "drop_x": round(float(rng.uniform(-0.34, -0.32)), 4),
            "drop_y": round(float(rng.uniform(0.305, 0.335)), 4),
            "target_bucket": "FACE_DOWN_FLIP",
        })
    mpath = bdir / "manifest.json"
    mpath.write_text(json.dumps({"split": f"v10_zb125_{args.batch}", "count": len(eps), "episodes": eps}, indent=2) + "\n")

    rt = ROOT / "code/UR3_Conveyor_Scene/runtime"
    lab = rt / "vendor/IsaacLab"
    pp = [str(rt)] + [str(p) for p in sorted((lab / "source").iterdir()) if p.is_dir()]
    env = dict(os.environ)
    env.update({
        "CUDA_VISIBLE_DEVICES": gpu_uuid,
        "UR3_SCENE_RUNTIME": str(rt),
        "ISAACLAB_PATH": str(lab),
        "PYTHONPATH": ":".join(pp),
        "OMNI_KIT_ACCEPT_EULA": "YES",
        "OMNI_KIT_DISABLE_TELEMETRY": "1",
        "IMAGEIO_FFMPEG_EXE": FFMPEG_BIN,
        "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json",
        "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
    })
    kit_args = (
        f"--portable-root {kit_root} --/log/file={bdir}/kit.log "
        "--/app/extensions/registryEnabled=false --/rtx/verifyDriverVersion/enabled=false "
        "--/rtx/rendermode=RaytracedLighting --/rtx/post/dlss/execMode=2 "
        "--/rtx/reflections/enabled=false --/rtx/indirectDiffuse/enabled=false "
        "--/rtx/ambientOcclusion/enabled=false --/renderer/multiGpu/enabled=false "
        "--/renderer/multiGpu/activeCudaGpus=0, --/plugins/carb.tasking.plugin/threadCount=5"
    )
    cmd = [
        "taskset", "-c", cpus,
        ISAAC_PY, "-u", ENV_SCRIPT,
        "--viz", "kit", "--livestream", "0", "--headless", "--device", "cuda:0",
        f"--kit_args={kit_args}",
        "--batch-manifest", str(mpath),
        "--no-overview",
        "--expert", json.dumps(cfg),
    ]
    t0 = time.monotonic()
    print(f"[ZB125 COLLECT START] {args.batch} ({count} eps) on GPU {args.gpu_id} cfg={cfg}", flush=True)
    with (bdir / "collect.log").open("w") as lf:
        subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)

    strict = ok = ik_bad = 0
    by_p = {}
    for ep in eps:
        rf = Path(ep["out"]) / "report.json"
        if not rf.is_file(): continue
        j = json.loads(rf.read_text())
        ik = j.get("ik_fail_count", 0)
        s = bool(j.get("success"))
        ang = float(j.get("final_label_up_angle_deg", 180.0))
        ob = bool(j.get("final_on_belt", False))
        st = bool(s and ik == 0 and ob and ang < 6.0)
        pid = ep["pouch_id"]
        by_p.setdefault(pid, [0, 0])
        by_p[pid][1] += 1
        if s: ok += 1
        if st:
            strict += 1
            by_p[pid][0] += 1
        if ik > 0: ik_bad += 1
    res = {"batch": args.batch, "total": count, "ok": ok, "strict": strict, "ik_bad": ik_bad, "by_pouch": by_p, "wall_s": round(time.monotonic() - t0, 1)}
    (bdir / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[ZB125 COLLECT DONE] {res}", flush=True)


if __name__ == "__main__":
    main()
