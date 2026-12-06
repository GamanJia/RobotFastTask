#!/usr/bin/env python3
"""Full-Graph (54.7ms!) variance-collapse + V12/V13 anchored soup + camera-causal alignment + Jev-retry sweep on GPU 4."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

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
V12_V13_SOUP = "/data/llj/llj_remote_eval/soups/soup_soft_v12_65_v13s1500_35.pt"

EVAL_ROOT = WORK / "evals_fullgraph"
EVAL_ROOT.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = WORK / "fullgraph_summary.json"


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


def parse_mot_meta(out_dir: Path) -> dict:
    log_p = out_dir / "mot_server.log"
    info = {"fg_enabled": False, "steady_infer_ms": None}
    if not log_p.is_file():
        return info
    txt = log_p.read_text(encoding="utf-8", errors="ignore")
    info["fg_enabled"] = '"enabled": true' in txt
    m = re.search(r'"steady_infer_ms":\s*([0-9.]+)', txt)
    if m:
        info["steady_infer_ms"] = float(m.group(1))
    return info


def summarize(out_dir: Path, flow_mode: str, ckpt: str, extra_flags: list[str]) -> dict:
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
    mot = parse_mot_meta(out_dir)
    safe = (clamps == 0 and contacts == 0 and b75 == 0 and min_art >= 11.5)
    return {
        "name": out_dir.name, "flow_mode": flow_mode, "ckpt": Path(ckpt).name, "ckpt_path": ckpt,
        "extra_flags": extra_flags, "ok": ok, "total": len(eps), "ang15": a15,
        "up": f"{up_ok}/4", "poly": f"{poly_ok}/12", "bub": f"{bub_ok}/4",
        "clamps": clamps, "me": me, "min_art_mm": round(min_art, 2),
        "contact_ticks": contacts, "below_7_5_ticks": b75, "safe": safe,
        "fg_enabled": mot["fg_enabled"], "steady_infer_ms": mot["steady_infer_ms"],
        "failed": [e["seed"] for e in eps if not e.get("success")],
    }


def run_eval(name: str, ckpt: str, flow_mode: str, extra_flags: list[str], results: list[dict]) -> dict:
    od = EVAL_ROOT / name
    if (od / "panel_summary.json").is_file():
        s = summarize(od, flow_mode, ckpt, extra_flags)
        print(f"[CACHED] {name}: ok={s['ok']}/20 steady={s['steady_infer_ms']}ms fg={s['fg_enabled']}", flush=True)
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
            "--gpu", "4", "--soft-parcel-run-dir", V12_RUN, "--soft-parcel-ckpt", ckpt,
            "--jev-lora-dir", JEV_DIR, "--panel-dir", DEV_SEEN_20, "--out-dir", str(od),
            "--measured-request-delay", "--mesh-guard-mm", "12", "--measured-mesh-brake",
            "--brake-mesh-bounds", "--brake-recover-from-measured", "--soft-full-graph",
            "--num-steps", "3", "--audit-belt-meshes", "--audit-articulated-clearance",
            "--audit-grasp-motion", "--no-quad",
            *extra_flags,
        ]
        t0 = time.time()
        print(f"[START {attempt}/3] {name} mode={flow_mode} ckpt={Path(ckpt).name} flags={extra_flags}", flush=True)
        with (od / "driver.log").open("w") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        if (od / "panel_summary.json").is_file():
            s = summarize(od, flow_mode, ckpt, extra_flags)
            print(
                f"[DONE {dt:.0f}s] {name}: ok={s['ok']}/20 ang15={s['ang15']} up={s['up']} poly={s['poly']} "
                f"bub={s['bub']} clamps={s['clamps']} me={s['me']} min_art={s['min_art_mm']}mm "
                f"steady={s['steady_infer_ms']}ms fg={s['fg_enabled']} fails={s['failed']}",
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
    specs = [
        ("v12_soup_fg_zero", V12_SOUP, "zero", []),
        ("v12_soup_fg_scale03", V12_SOUP, "scale03", []),
        ("v12_65_v13s1500_35_fg_default", V12_V13_SOUP, "default", []),
        ("v12_65_v13s1500_35_fg_zero", V12_V13_SOUP, "zero", []),
        ("v12_soup_fg_cam_align", V12_SOUP, "default", ["--belt-latency-lead", "--visual-pick-correction", "--center-placement"]),
        ("v12_soup_fg_jev_retry", V12_SOUP, "default", ["--enable-retry", "--retry-from-current"]),
    ]
    cands = [run_eval(*sp, results) for sp in specs]
    safe = [c for c in cands if c["safe"]]
    if safe:
        best = max(safe, key=lambda s: (s["ok"], s["ang15"], -s["me"], s["min_art_mm"]))
        print(f"\n=== BEST SAFE: {best['name']} ok={best['ok']}/20 -> running rep2 & rep3 ===\n", flush=True)
        if best["ok"] >= 16:
            for rep in (2, 3):
                run_eval(f"{best['name']}_rep{rep}", best["ckpt_path"], best["flow_mode"], best["extra_flags"], results)
    print("\n=== FULLGRAPH SWEEP DONE ===", flush=True)


if __name__ == "__main__":
    main()
