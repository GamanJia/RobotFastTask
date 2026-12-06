#!/usr/bin/env python3
"""Final Soft Parcel Lock on GPU 4 (real wall-clock async, 12mm guard, 90Hz articulated clearance audit):
Tests ultra-low-latency --compact-prompt --soft-full-graph (eliminating 4-7 frame jitter spikes!) on V14_s1500 & V12_soup
(pure native) PLUS Track B verified 0-IK-rejection camera-depth recovery, then auto-confirms 3 reps on winner(s)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

GPU_UUID = "GPU-4167dbe7-9549-b64e-9c7d-4de43abd35d4"
ROOT = Path("/data/llj/llj_remote_eval/ur3_conveyor_handoff")
PY_IMG = str(ROOT / ".venvs/imagewam/bin/python")
WORK = Path("/data/llj/llj_imagewam_remote_runs/ag_soft_v14_flowmean")
EVAL_PY = str(WORK / "harness/eval_soft_parcel_imagewam.py")
FFMPEG_STATIC = "/data/llj/ur3_p0_remote_20261201/ur3_conveyor_handoff/env/local/bin/ffmpeg"
PYTHONPATH_EVAL = (
    "/data/llj/llj_remote_eval/ur3_conveyor_handoff/third_party/ImageWAM/src:"
    "/data/llj/llj_remote_eval/ur3_conveyor_handoff/third_party/flux2/src:"
    "/data/llj/llj_remote_eval/ur3_conveyor_handoff/third_party/flux2"
)
JEV_DIR = "/data/llj/llj_remote_eval/models/brain_visual_jev_2b_v21_q1route"
DEV_SEEN_20 = "/data/llj/llj_remote_eval/ur3_conveyor_soft_parcel/runs/dataset_v1/dev_seen_20"

V12_RUN = "/data/llj/llj_imagewam_remote_runs/runs/ur3_iwam_Soft_V12_CLGoldRFT_FromV11soup_r64_s2000"
V12_SOUP = "/data/llj/llj_remote_eval/soups/soup_soft_v12_s1500_50_s2000_50.pt"
V14_RUN = "/data/llj/llj_imagewam_remote_runs/runs/ur3_iwam_Soft_V14_Anchored241CLGold_FromV12V13_r64_s1500"
V14_S1500 = f"{V14_RUN}/checkpoints/weights/step_001500.pt"

EVAL_ROOT = WORK / "evals_final_lock"
EVAL_ROOT.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = WORK / "soft_final_lock_summary.json"

TRACKB_RETRY = [
    "--enable-retry", "--retry-depth-plan", "--retry-from-current",
    "--retry-center-on-midplane", "--retry-analytic-ik", "--retry-arm-by-reach",
    "--retry-both-arm-workspace", "--retry-on-belt-track",
]


def wait_gpu4_idle() -> None:
    streak = 0
    while streak < 3:
        ident, mem_s = subprocess.check_output(
            ["nvidia-smi", "-i", "4", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().split(", ")
        apps = [
            a.strip()
            for a in subprocess.check_output(
                ["nvidia-smi", "-i", "4", "--query-compute-apps=pid", "--format=csv,noheader"],
                text=True,
            ).splitlines()
            if a.strip()
        ]
        if ident == GPU_UUID and int(mem_s) < 500 and not apps:
            streak += 1
        else:
            streak = 0
        time.sleep(3)


def summarize(out_dir: Path, run_dir: str, ckpt: str, flow_mode: str, num_steps: int, extra_flags: list[str]) -> dict:
    j = json.loads((out_dir / "panel_summary.json").read_text(encoding="utf-8"))
    eps = j["episodes_detail"]
    ok = sum(1 for e in eps if e.get("success"))
    a15 = sum(1 for e in eps if e.get("final_label_up_angle_deg", 180) < 15)
    up_ok = sum(1 for e in eps if e.get("face_init") == "up" and e.get("success"))
    bub_ok = sum(1 for e in eps if e.get("seed") in (9006, 9007, 9016, 9017) and e.get("success"))
    poly_ok = sum(
        1 for e in eps
        if e.get("face_init") == "down" and e.get("seed") not in (9006, 9007, 9016, 9017) and e.get("success")
    )
    clamps = int(j.get("total_guard_clamps", 0))
    me = sum(int(e.get("mesh_edits", 0)) for e in eps)
    arts = [e.get("articulated_clearance", {}) for e in eps if isinstance(e.get("articulated_clearance"), dict)]
    min_art = min((float(a.get("min_mm", 999)) for a in arts), default=-1.0)
    contacts = sum(int(a.get("contact_ticks", 0)) for a in arts)
    b75 = sum(int(a.get("below_7_5_ticks", 0)) for a in arts)
    dels = [rt["wall_ms"] for e in eps for rt in e.get("request_timings", [])]
    med_req = round(float(np.median(dels)), 1) if dels else -1.0
    p95_req = round(float(np.percentile(dels, 95)), 1) if dels else -1.0
    retries = sum(1 for e in eps if e.get("retry_frame") is not None)
    mot_txt = (out_dir / "mot_server.log").read_text(errors="ignore") if (out_dir / "mot_server.log").is_file() else ""
    m = re.search(r'"steady_infer_ms":\s*([0-9.]+)', mot_txt)
    steady = float(m.group(1)) if m else -1.0
    safe = (clamps == 0 and contacts == 0 and b75 == 0 and min_art >= 11.5)
    return {
        "name": out_dir.name, "run_dir": run_dir, "ckpt": Path(ckpt).name, "ckpt_path": ckpt,
        "flow_mode": flow_mode, "num_steps": num_steps, "extra_flags": extra_flags,
        "ok": ok, "total": len(eps), "ang15": a15,
        "up": f"{up_ok}/4", "poly": f"{poly_ok}/12", "bub": f"{bub_ok}/4",
        "clamps": clamps, "me": me, "min_art_mm": round(min_art, 2),
        "contact_ticks": contacts, "below_7_5_ticks": b75, "safe": safe,
        "steady_infer_ms": steady, "med_req_ms": med_req, "p95_req_ms": p95_req,
        "retries": retries, "failed": [e["seed"] for e in eps if not e.get("success")],
    }


def run_eval(name: str, run_dir: str, ckpt: str, flow_mode: str, num_steps: int, extra_flags: list[str], results: list[dict]) -> dict:
    od = EVAL_ROOT / name
    if (od / "panel_summary.json").is_file():
        s = summarize(od, run_dir, ckpt, flow_mode, num_steps, extra_flags)
        print(f"[CACHED] {name}: ok={s['ok']}/20 steady={s['steady_infer_ms']}ms med={s['med_req_ms']}ms p95={s['p95_req_ms']}ms", flush=True)
        results.append(s)
        SUMMARY_PATH.write_text(json.dumps(results, indent=2) + "\n")
        return s

    env = dict(
        os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=PYTHONPATH_EVAL,
        IMAGEIO_FFMPEG_EXE=FFMPEG_STATIC, IMAGEWAM_FLOW_MODE=flow_mode,
        TRITON_CACHE_DIR=str(WORK / "triton_cache"), CUDA_CACHE_PATH=str(WORK / "cuda_cache"),
    )
    for attempt in range(1, 4):
        wait_gpu4_idle()
        if od.exists():
            shutil.rmtree(od)
        od.mkdir(parents=True, exist_ok=True)
        cmd = [
            PY_IMG, "-Bu", EVAL_PY,
            "--gpu", "4", "--soft-parcel-run-dir", run_dir, "--soft-parcel-ckpt", ckpt,
            "--jev-lora-dir", JEV_DIR, "--panel-dir", DEV_SEEN_20, "--out-dir", str(od),
            "--measured-request-delay", "--mesh-guard-mm", "12", "--measured-mesh-brake",
            "--brake-mesh-bounds", "--brake-recover-from-measured",
            "--compact-prompt", "--soft-full-graph",
            "--num-steps", str(num_steps),
            "--audit-belt-meshes", "--audit-articulated-clearance",
            "--audit-grasp-motion", "--no-quad",
            *extra_flags,
        ]
        t0 = time.time()
        print(f"[START {attempt}/3] {name} mode={flow_mode} ode={num_steps} retry={bool(extra_flags)}", flush=True)
        with (od / "driver.log").open("w") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        if (od / "panel_summary.json").is_file():
            s = summarize(od, run_dir, ckpt, flow_mode, num_steps, extra_flags)
            print(
                f"[DONE {dt:.0f}s] {name}: ok={s['ok']}/20 up={s['up']} poly={s['poly']} bub={s['bub']} "
                f"clamps={s['clamps']} me={s['me']} min_art={s['min_art_mm']}mm "
                f"steady={s['steady_infer_ms']}ms med={s['med_req_ms']}ms p95={s['p95_req_ms']}ms "
                f"retries={s['retries']} fails={s['failed']}",
                flush=True,
            )
            results.append(s)
            SUMMARY_PATH.write_text(json.dumps(results, indent=2) + "\n")
            return s
        print(f"[RETRY {attempt}/3] {name} rc={proc.returncode} dt={dt:.0f}s", flush=True)
        time.sleep(5)
    raise RuntimeError(f"Failed {name}")


def main() -> None:
    results: list[dict] = []
    # Stage 1: Pure-Native ultra-low-latency --compact-prompt --soft-full-graph
    nat_specs = [
        ("v14_s1500_compact_ode3_zero", V14_RUN, V14_S1500, "zero", 3, []),
        ("v14_s1500_compact_ode2_zero", V14_RUN, V14_S1500, "zero", 2, []),
        ("v14_s1500_compact_ode3_default", V14_RUN, V14_S1500, "default", 3, []),
        ("v12_soup_compact_ode3_default", V12_RUN, V12_SOUP, "default", 3, []),
    ]
    nat_res = [run_eval(*sp, results) for sp in nat_specs]

    # Stage 2: Track B verified 0-IK-rejection camera-depth recovery on top of best pure-native model
    retry_specs = [
        ("v14_s1500_compact_ode3_zero_trackbretry", V14_RUN, V14_S1500, "zero", 3, TRACKB_RETRY),
        ("v12_soup_compact_ode3_def_trackbretry", V12_RUN, V12_SOUP, "default", 3, TRACKB_RETRY),
    ]
    retry_res = [run_eval(*sp, results) for sp in retry_specs]

    # Stage 3: Confirm rep2 & rep3 on best Pure-Native AND (if better & safe) best Track-B-Retry!
    safe_nat = [r for r in nat_res if r["safe"]]
    if safe_nat:
        best_nat = max(safe_nat, key=lambda s: (s["ok"], s["ang15"], -s["me"], s["min_art_mm"]))
        print(f"\n=== CONFIRMING BEST PURE-NATIVE: {best_nat['name']} ({best_nat['ok']}/20) ===", flush=True)
        sc = [best_nat["ok"]]
        for rep in (2, 3):
            r = run_eval(f"{best_nat['name']}_rep{rep}", best_nat["run_dir"], best_nat["ckpt_path"], best_nat["flow_mode"], best_nat["num_steps"], [], results)
            sc.append(r["ok"])
        print(f"[PURE-NATIVE 3-REP] {best_nat['name']}: scores={sc} mean={sum(sc)/3:.2f}/20", flush=True)

    safe_ret = [r for r in retry_res if r["safe"]]
    if safe_ret:
        best_ret = max(safe_ret, key=lambda s: (s["ok"], s["ang15"], -s["me"], s["min_art_mm"]))
        if not safe_nat or best_ret["ok"] > best_nat["ok"]:
            print(f"\n=== CONFIRMING BEST TRACKB-RETRY: {best_ret['name']} ({best_ret['ok']}/20) ===", flush=True)
            sc = [best_ret["ok"]]
            for rep in (2, 3):
                r = run_eval(f"{best_ret['name']}_rep{rep}", best_ret["run_dir"], best_ret["ckpt_path"], best_ret["flow_mode"], best_ret["num_steps"], best_ret["extra_flags"], results)
                sc.append(r["ok"])
            print(f"[TRACKB-RETRY 3-REP] {best_ret['name']}: scores={sc} mean={sum(sc)/3:.2f}/20", flush=True)

    print("\n=== SOFT FINAL LOCK COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
