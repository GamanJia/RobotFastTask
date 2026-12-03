#!/usr/bin/env python3
"""Coverage-Reward Gold Self-Rollout Collector for ImageWAM (Local GPU 1 / NUMA0 ONLY).

Generates brand-new, unscreened random-crumple conveyor scenes (exact `generate_blind_test_v1.py`
physics & distribution, strictly disjoint seeds >= 2026113001, 0/26 eval+blind AND 0/1269 train
overlap verified by both seed and cloth-vertex SHA-256), runs our strongest diverse ImageWAM
champions (`S12-35/65`, `soup3_50_50`, `1269->400 Polish s800`) with Best-of-2 stochastic draws
(all 3 cameras recorded: main + wrist_left + wrist_right), and harvests ONLY ULTRA-CLEAN GOLD WINS:
  - body_coverage >= 0.76 (short `top_short_tshirt3`) / >= 0.73 (long `top_long_010` & `long0`)
  - 0 safety aborts (`smoke_abort is None`) & `min_gripper_clearance_m >= 0.008` (8.0 mm)
  - `endpoint_on_belt_fraction >= 0.95` & `endpoint_below_3cm_fraction >= 0.90`
  - `endpoint_both_released == True` & both arms attached (>= 3 nodes)
  - `t_laydown <= 5.5s` & official 70%-body stable-0.5s confirmation achieved
  - All 3 MP4s (`main.mp4`, `wrist_left.mp4`, `wrist_right.mp4`) ffmpeg-verified & frame-aligned
    with `joints.npz` (ready for immediate LeRobot v2 packing!).

Hardware Isolation:
  - Local GPU 1 ONLY (`GPU-92242dd2-a0bc-2676-f0c5-44aac0bf774f`)
  - NUMA 0 CPUs ONLY: 0-15 Policy Server, 16-31 Isaac Sim
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PREV = ROOT / "experiments/ur3_tda_sa_20261126"
EVAL_DIR = ROOT / "experiments/evaluation/top_mixed_400_speed_quality_20261124"
BASE_EVAL = ROOT / "experiments/evaluation/top_mixed_400_paired_20261124"
SIM_REF = ROOT / "experiments/evaluation/top_short_135_validation_hybrid_20261120"
ARCHIVE = ROOT / "runs/fast_manipulation/e15d/11-17_short_exposed_shoulders_lift"

sys.path[:0] = [str(PREV), str(EVAL_DIR), str(SIM_REF)]
from score_deadline import digest, read, write
from score_speed_quality import score
from rescore_body_coverage import BODY_COVERAGE
import run_cases as sim
import run_closed_loop_eval as base_eval

# GPU/NUMA isolation profiles (STRICTLY GPU 1 & GPU 2 ONLY; GPU 0 & GPU 3 forbidden!)
GPU_PROFILES = {
    "1": {
        "uuid": "GPU-92242dd2-a0bc-2676-f0c5-44aac0bf774f",
        "numa_node": 0,
        "srv_cpus": "0-15",
        "sim_cpus": "16-31",
        "kit_dir": "_kit_portable_imagewam",
    },
    "2": {
        "uuid": "GPU-83bb71cf-d906-7e6e-ad35-fb2e004e8528",
        "numa_node": 1,
        "srv_cpus": "32-39",
        "sim_cpus": "40-47",
        "kit_dir": "../ur3_tda_sa_20261126/_kit_portable",
    },
}
GPU1_UUID = GPU_PROFILES["1"]["uuid"]
NUMA_NODE = 0
SRV_CPUS = GPU_PROFILES["1"]["srv_cpus"]
SIM_CPUS = GPU_PROFILES["1"]["sim_cpus"]

SHORT_APP = ARCHIVE / "grip_speed70_production90/source/appearance/top_short_tshirt3"
LONG_APP = ARCHIVE / "long_sleeve_landing_production85_60/styled_source/appearance"

# Exact 12-slot balanced cyclic distribution matching blind_test_12_v1
# (50% short / 33.3% top_long_010 / 16.7% long0 across all canonical fabrics)
CYCLE_12 = [
    {"garment_type": "short", "garment_name": "top_short_tshirt3", "material": "asset_default"},
    {"garment_type": "long",  "garment_name": "top_long_010",      "material": "asset_default"},
    {"garment_type": "short", "garment_name": "top_short_tshirt3", "material": "Fabric040"},
    {"garment_type": "long",  "garment_name": "long0",             "material": "asset_default"},
    {"garment_type": "short", "garment_name": "top_short_tshirt3", "material": "Fabric045"},
    {"garment_type": "long",  "garment_name": "top_long_010",      "material": "Fabric040"},
    {"garment_type": "short", "garment_name": "top_short_tshirt3", "material": "asset_default"},
    {"garment_type": "long",  "garment_name": "top_long_010",      "material": "Fabric045"},
    {"garment_type": "short", "garment_name": "top_short_tshirt3", "material": "Fabric040"},
    {"garment_type": "long",  "garment_name": "long0",             "material": "Fabric040"},
    {"garment_type": "short", "garment_name": "top_short_tshirt3", "material": "Fabric045"},
    {"garment_type": "long",  "garment_name": "top_long_010",      "material": "Fabric034"},
]

# Long-boosted 12-slot cycle (33.3% short / 33.3% top_long_010 / 33.3% long0) to fix 4x long0 deficit!
CYCLE_12_LONG_BOOST = [
    {"garment_type": "long",  "garment_name": "long0",             "material": "asset_default"},
    {"garment_type": "short", "garment_name": "top_short_tshirt3", "material": "asset_default"},
    {"garment_type": "long",  "garment_name": "top_long_010",      "material": "asset_default"},
    {"garment_type": "long",  "garment_name": "long0",             "material": "Fabric040"},
    {"garment_type": "short", "garment_name": "top_short_tshirt3", "material": "Fabric040"},
    {"garment_type": "long",  "garment_name": "top_long_010",      "material": "Fabric040"},
    {"garment_type": "long",  "garment_name": "long0",             "material": "Fabric045"},
    {"garment_type": "short", "garment_name": "top_short_tshirt3", "material": "Fabric045"},
    {"garment_type": "long",  "garment_name": "top_long_010",      "material": "Fabric045"},
    {"garment_type": "long",  "garment_name": "long0",             "material": "Fabric034"},
    {"garment_type": "short", "garment_name": "top_short_tshirt3", "material": "asset_default"},
    {"garment_type": "long",  "garment_name": "top_long_010",      "material": "Fabric034"},
]

CHAMPIONS = {
    "champ_50_50": {
        "name": "champ_50_50",
        "run_dir": Path("/data2/llj_imagewam_20261127/runs/ur3_iwam_elite400_fastpull_s3000"),
        "checkpoint": Path("/data2/llj_imagewam_20261127/runs/ur3_iwam_elite400_fastpull_s3000/checkpoints/weights/soup_B2s2000_50_S12_50.pt"),
    },
    "s12_35_65": {
        "name": "s12_35_65",
        "run_dir": Path("/data2/llj_imagewam_20261127/runs/ur3_flux2_4b_stage2_actprec_s4000"),
        "checkpoint": Path("/data2/llj_imagewam_20261127/runs/ur3_flux2_4b_stage2_actprec_s4000/checkpoints/weights/soup_s1s3000_35_s2s4000_65.pt"),
    },
    "soup3_50_50": {
        "name": "soup3_50_50",
        "run_dir": Path("/data2/llj_imagewam_20261127/runs/ur3_flux2_4b_stage3_bal_s2500"),
        "checkpoint": Path("/data2/llj_imagewam_20261127/runs/ur3_flux2_4b_stage3_bal_s2500/checkpoints/weights/soup3_50_50.pt"),
    },
    "polish_s800": {
        "name": "polish_s800",
        "run_dir": Path("/data2/llj_imagewam_20261127/runs/ur3_1269_to_400_polish_s800"),
        "checkpoint": Path("/data2/llj_imagewam_20261127/runs/ur3_1269_to_400_polish_s800/checkpoints/weights/step_000800.pt"),
    },
    "b1_s4000": {
        "name": "b1_s4000",
        "run_dir": Path("/data2/llj_imagewam_20261127/runs/ur3_iwam_1269bal_400up_s12000"),
        "checkpoint": Path("/data2/llj_imagewam_20261127/runs/ur3_iwam_1269bal_400up_s12000/checkpoints/weights/step_004000.pt"),
    },
    "b1_s4000_soup50": {
        "name": "b1_s4000_soup50",
        "run_dir": Path("/data2/llj_imagewam_20261127/runs/ur3_iwam_1269bal_400up_s12000"),
        "checkpoint": Path("/data2/llj_imagewam_20261127/runs/ur3_iwam_1269bal_400up_s12000/checkpoints/weights/soup_B1s4000_50_S12_50.pt"),
    },
    "b1_s8000": {
        "name": "b1_s8000",
        "run_dir": Path("/data2/llj_imagewam_20261127/runs/ur3_iwam_1269bal_400up_s12000"),
        "checkpoint": Path("/data2/llj_imagewam_20261127/runs/ur3_iwam_1269bal_400up_s12000/checkpoints/weights/step_008000.pt"),
    },
}

EXCLUDED_26_OFFICIAL = {
    # expert6
    171904897, 191800983, 171903567, 191905271, 171904727, 191905052,
    # hard8 (+ typo guard 191902281)
    171904105, 191901413, 171902811, 191901074, 171902281, 191903341, 171901385, 191906885, 191902281,
    # blind12
    *range(2026112801, 2026112813),
}


def check_gpu1_numa0_health() -> None:
    fields = Path("/proc/meminfo").read_text().splitlines()
    avail_kb = int(next(r.split()[1] for r in fields if r.startswith("MemAvailable:")))
    if avail_kb < 48 * 1024**2:
        raise RuntimeError(f"Low MemAvailable: {avail_kb / 1024**2:.1f} GiB")
    numa = Path(f"/sys/devices/system/node/node{NUMA_NODE}/meminfo").read_text().splitlines()
    nmap = {r.split()[2].rstrip(":"): int(r.split()[3]) for r in numa if len(r.split()) >= 4}
    n_avail_kb = nmap.get("MemFree", 0) + nmap.get("FilePages", 0)
    if n_avail_kb < 24 * 1024**2:
        raise RuntimeError(f"Low NUMA{NUMA_NODE} MemFree+FilePages: {n_avail_kb / 1024**2:.1f} GiB")
    out = subprocess.check_output(
        [
            "nvidia-smi", "-i", GPU1_UUID,
            "--query-gpu=temperature.gpu,ecc.errors.uncorrected.volatile.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=8,
    ).strip()
    temp, ecc = [int(x.strip()) for x in out.split(",")]
    if temp >= 82 or ecc != 0:
        raise RuntimeError(f"GPU 1 ({GPU1_UUID}) unhealthy: temp={temp}C ecc={ecc}")


def cloth_key(npz_path: Path, expected_vertices: int | None = None, expected_seed: int | None = None) -> str:
    with np.load(npz_path, allow_pickle=False) as state:
        cloth = state["nodal_state"]
        if expected_seed is not None:
            assert int(state["seed"]) == expected_seed, f"Seed mismatch: {state['seed']} != {expected_seed}"
        if expected_vertices is not None:
            for val, shape in ((cloth, (1, expected_vertices, 6)), (state["q"], (2, 10)), (state["dq"], (2, 10))):
                assert val.shape == shape and np.isfinite(val).all(), f"Bad shape/finite: {val.shape} vs {shape}"
        return hashlib.sha256(cloth[0, :, :3].tobytes()).hexdigest()


def collect_excluded_seeds_and_states() -> tuple[set[int], set[str]]:
    """Collect ALL seeds & cloth-vertex SHA-256 hashes from expert6 + hard8 + blind12 + top_mixed_1269."""
    excluded_seeds: set[int] = set(EXCLUDED_26_OFFICIAL)
    excluded_keys: set[str] = set()

    # 1. All 26 official eval + blind scenes (expert6, hard8, blind12)
    for panel_name in ("expert6", "hard8", "blind12"):
        for sc in base_eval.load_panel(panel_name):
            excluded_seeds.add(int(sc["seed"]))
            if sc.get("initialization_seed") is not None:
                excluded_seeds.add(int(sc["initialization_seed"]))
            if sc.get("initial_position_sha256"):
                excluded_keys.add(str(sc["initial_position_sha256"]))
            p = Path(sc["initial_state"])
            if p.is_file():
                excluded_keys.add(cloth_key(p))

    # 2. All 1,269 episodes in top_mixed_1269_train
    src1269 = ROOT / "data/lerobot/top_mixed_1269_20261128/top_mixed_1269_train/meta/source_episodes.json"
    if src1269.is_file():
        for ep in json.loads(src1269.read_text()):
            excluded_seeds.add(int(ep["seed"]))
            if ep.get("cloth_position_sha256"):
                excluded_keys.add(str(ep["cloth_position_sha256"]))

    # 3. Archived top_short_135_20261118
    old_raw = ROOT / "data/raw/top_short_135_20261118"
    if old_raw.is_dir():
        for p in old_raw.glob("*/belt_start_state.npz"):
            with np.load(p, allow_pickle=False) as st:
                excluded_seeds.add(int(st["seed"]))
            excluded_keys.add(cloth_key(p))

    return excluded_seeds, excluded_keys


def resolve_render_asset(garment_name: str, material: str) -> Path:
    garment_dir = ROOT / "data/fast_manipulation/e15b" / garment_name
    if material == "asset_default":
        asset = garment_dir / "garment.usdc"
    elif garment_name == "top_short_tshirt3":
        asset = SHORT_APP / material / "garment.usdc"
    else:
        asset = LONG_APP / garment_name / material / "garment.usdc"
    if not asset.is_file():
        raise FileNotFoundError(f"Missing render asset: {asset}")
    return asset.resolve()


def build_kit_args(kit_root: Path, log_file: Path) -> str:
    return (
        f"--portable-root {kit_root} --/log/file={log_file} "
        "--/rtx/rendermode=RaytracedLighting --/rtx/post/dlss/execMode=2 "
        "--/rtx/reflections/enabled=false --/rtx/indirectDiffuse/enabled=false "
        "--/rtx/ambientOcclusion/enabled=false --/renderer/multiGpu/enabled=false "
        "--/renderer/multiGpu/activeCudaGpus=0, --/plugins/carb.tasking.plugin/threadCount=5"
    )


def run_isaac(cmd: list[str], env: dict[str, str], log_path: Path, timeout_s: int = 420, socket_path: Path | None = None) -> None:
    check_gpu1_numa0_health()
    t0 = time.monotonic()
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            while proc.poll() is None:
                check_gpu1_numa0_health()
                if socket_path is not None and not socket_path.is_socket():
                    raise RuntimeError(f"Policy socket disappeared during rollout: {socket_path}")
                if time.monotonic() - t0 > timeout_s:
                    raise TimeoutError(f"Isaac Sim timed out after {timeout_s}s: {log_path}")
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    continue
            if proc.returncode != 0:
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                pass


def ensure_scene_initial_state(
    slot_idx: int,
    base_seed: int,
    spec: dict,
    out_dir: Path,
    kit_root: Path,
    base_entry: Path,
    layout_path: Path,
    home_path: Path,
    sim_env: dict[str, str],
    excluded_seeds: set[int],
    excluded_keys: set[str],
    seconds: float,
    after: float,
    policy_duration: float,
) -> dict:
    """Generate (or reload cached) unbiased unscreened random crumple initial state."""
    kind = spec["garment_type"]
    garment_name = spec["garment_name"]
    material = spec["material"]
    garment_dir = (ROOT / "data/fast_manipulation/e15b" / garment_name).resolve()
    render_asset = resolve_render_asset(garment_name, material)
    with np.load(garment_dir / "flat.npz", allow_pickle=False) as fl:
        n_vertices = len(fl["positions"])

    scenes_dir = out_dir / "scenes_meta"
    init_dir = out_dir / "initial_states"
    gen_dir = out_dir / "raw_generation"
    for d in (scenes_dir, init_dir, gen_dir):
        d.mkdir(parents=True, exist_ok=True)

    scene_meta_path = scenes_dir / f"slot_{slot_idx:04d}.json"
    if scene_meta_path.is_file():
        sc = read(scene_meta_path)
        if Path(sc["initial_state"]).is_file():
            excluded_seeds.add(int(sc["seed"]))
            excluded_keys.add(str(sc["initial_position_sha256"]))
            return sc

    seed = int(base_seed)
    attempt = 0
    while True:
        while seed in excluded_seeds:
            seed += 10000
        attempt += 1
        raw_case = gen_dir / f"slot{slot_idx:04d}_{kind}_{seed}"
        if raw_case.exists():
            shutil.rmtree(raw_case)
        raw_case.mkdir(parents=True, exist_ok=True)
        kit = build_kit_args(kit_root, raw_case / "kit.log")
        gen_cmd = [
            "taskset", "-c", SIM_CPUS,
            str(sim.ISAAC), "-u", str(base_entry),
            "--viz", "kit", "--livestream", "0", "--device", "cuda:0", "--kit_args=" + kit,
            "--mode", "transport", "--headless",
            "--layout", str(layout_path),
            "--home", str(home_path),
            "--garment-dir", str(garment_dir),
            "--evaluation-render-asset", str(render_asset),
            "--seed", str(seed),
            "--settle", "4.2", "--hide-settle",
            "--drop-x", "-0.42", "--drop-y", "0.37",
            "--speed", "0.05", "--seconds", "0.2",
            "--gravity", "19.62", "--rest", "asset", "--bend-k", "20.0",
            "--grip-stiffness", "50.0", "--grip-effort", "6.0",
            "--attach-local", ".03", "--air-snap", ".015",
            "--out", str(raw_case),
        ]
        t0 = time.monotonic()
        run_isaac(gen_cmd, sim_env, raw_case / "run.log", timeout_s=480)
        raw_report = raw_case / "report.json"
        raw_npz = raw_case / "belt_start_state.npz"
        if not (raw_report.is_file() and raw_npz.is_file()):
            shutil.rmtree(raw_case, ignore_errors=True)
            excluded_seeds.add(seed)
            seed += 10000
            continue

        rep = read(raw_report)
        bad_start = bool(rep.get("bad_start", True))
        on_belt = float(rep.get("start_on_belt_fraction", 0.0))
        if bad_start or on_belt < 0.95:
            print(f"  [gen slot {slot_idx:04d}] reject landing seed={seed} bad_start={bad_start} on_belt={on_belt:.3f}", flush=True)
            shutil.rmtree(raw_case, ignore_errors=True)
            excluded_seeds.add(seed)
            seed += 10000
            continue

        ck = cloth_key(raw_npz, expected_vertices=n_vertices, expected_seed=seed)
        if ck in excluded_keys:
            print(f"  [gen slot {slot_idx:04d}] reject duplicate cloth_key seed={seed}", flush=True)
            shutil.rmtree(raw_case, ignore_errors=True)
            excluded_seeds.add(seed)
            seed += 10000
            continue

        target_npz = init_dir / f"{kind}_{seed}.npz"
        shutil.copyfile(raw_npz, target_npz)
        assert digest(target_npz) == digest(raw_npz)
        shutil.rmtree(raw_case, ignore_errors=True)  # keep disk clean

        excluded_seeds.add(seed)
        excluded_keys.add(ck)
        eval_args = [
            "--mode", "demo", "--headless",
            "--layout", str(layout_path),
            "--home", str(home_path),
            "--garment-dir", str(garment_dir),
            "--evaluation-render-asset", str(render_asset),
            "--expert-start-checkpoint", str(target_npz),
            "--seed", str(seed),
            "--settle", "0", "--hide-settle",
            "--seconds", str(seconds), "--after", str(after),
            "--policy-duration", str(policy_duration), "--policy-execute-steps", "5", "--stable-policy-executor",
            "--attach-local", ".03", "--air-snap", ".015",
            "--expert", json.dumps({"close_w": 0.004, "t_settle": 0.05}),
            "--speed", "0.05", "--gravity", "19.62", "--rest", "asset",
            "--bend-k", "20.0", "--grip-stiffness", "50.0", "--grip-effort", "6.0",
        ]
        sc = {
            "slot_idx": slot_idx,
            "seed": seed,
            "initialization_seed": seed,
            "garment_type": kind,
            "garment_name": garment_name,
            "material": material,
            "start_on_belt_fraction": on_belt,
            "initial_state": str(target_npz),
            "initial_sha256": digest(target_npz),
            "initial_position_sha256": ck,
            "render_asset": str(render_asset),
            "arguments": eval_args,
            "noise_seed_base": int(ck[:7], 16),
            "gen_wall_s": round(time.monotonic() - t0, 1),
        }
        write(scene_meta_path, sc)
        print(
            f"[gen slot {slot_idx:04d}] seed={seed} {garment_name}/{material} "
            f"on_belt={on_belt:.3f} wall={sc['gen_wall_s']}s (attempt {attempt})",
            flush=True,
        )
        return sc


def verify_3cam_and_joints(case_dir: Path, ffmpeg_bin: str) -> tuple[bool, int, str]:
    """Verify all 3 MP4s (ffmpeg decode + resolution + 30fps + exact frame alignment with joints.npz)."""
    jp = case_dir / "joints.npz"
    if not jp.is_file():
        return False, 0, "missing joints.npz"
    try:
        with np.load(jp, allow_pickle=False) as z:
            dt_s = float(z["dt_s"])
            if abs(dt_s - 1.0 / 90.0) > 1e-6:
                return False, 0, f"bad dt_s={dt_s}"
            ticks, ct = z["frame_tick"], z["cmd_tick"]
            n = len(ticks)
            if n < 30 or not (np.diff(ticks) > 0).all() or not (np.diff(ct) > 0).all():
                return False, 0, f"bad ticks n={n}"
            applied = np.searchsorted(ct, ticks, side="right") - 1
            if applied.min() < 0:
                return False, 0, "applied.min() < 0"
            if not (np.isfinite(z["q"]).all() and np.isfinite(z["q_cmd"]).all() and np.isfinite(z["width_cmd"]).all()):
                return False, 0, "non-finite joints"
    except Exception as exc:
        return False, 0, f"joints err: {exc}"

    cam_shapes = {
        "main.mp4": (480, 640, 3),
        "wrist_left.mp4": (240, 320, 3),
        "wrist_right.mp4": (240, 320, 3),
    }
    for cam, exp_shape in cam_shapes.items():
        mp4 = case_dir / cam
        if not mp4.is_file():
            return False, n, f"missing {cam}"
        try:
            base_eval.verify_mp4(mp4, ffmpeg_bin)
        except Exception as exc:
            return False, n, f"ffmpeg {cam}: {exc}"
        cap = cv2.VideoCapture(str(mp4), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        try:
            if not cap.isOpened():
                return False, n, f"cv2 open failed {cam}"
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            ok, frame = cap.read()
            if fc != n or abs(fps - 30.0) > 0.05 or not ok or tuple(frame.shape) != exp_shape:
                return False, n, f"{cam} mismatch fc={fc} vs {n}, fps={fps}, shape={frame.shape if ok else None}"
        finally:
            cap.release()
    return True, n, "ok"


def compute_laydown_time(report: dict, case_dir: Path) -> float | None:
    """Compute final laydown/release timestamp (s) after both arms attached."""
    attach = report.get("attach_log", [])
    detaches = [float(e["t_s"]) for e in attach if e.get("event") == "detach" and e.get("t_s") is not None]
    t_log = max(detaches) if detaches else None

    t_track = None
    qt_path = case_dir / "quality_track.npz"
    if qt_path.is_file():
        with np.load(qt_path, allow_pickle=False) as qt:
            t = qt["t_belt_s"]
            att = qt["attached"]  # [T, 2]
            if not att[-1].any() and att.any():
                last_att_idx = int(np.where(att.any(axis=1))[0][-1])
                if last_att_idx + 1 < len(t):
                    t_track = float(t[last_att_idx + 1])
                else:
                    t_track = float(t[-1])

    vals = [v for v in (t_log, t_track) if v is not None]
    return max(vals) if vals else None


def prune_non_gold_files(case_dir: Path) -> None:
    """Delete heavy media/arrays from non-gold rollouts while keeping compact JSON logs."""
    for fn in (
        "main.mp4", "wrist_left.mp4", "wrist_right.mp4",
        "joints.npz", "cloth_track.npz", "quality_track.npz",
        "gripper_clearance.npz", "robot_clearance.npz",
        "final_cloth.npz", "state_after_first_step.npz", "belt_start_state.npz",
        "main_initial.png", "main_final.png", "overview_initial.png", "overview_final.png",
        "wrist_left_initial.png", "wrist_left_final.png", "wrist_right_initial.png", "wrist_right_final.png",
    ):
        p = case_dir / fn
        if p.is_file():
            p.unlink()


def start_policy_server(
    champ: dict,
    out_dir: Path,
    num_steps: int,
    consensus_k: int = 1,
    consensus_mode: str = "medoid",
) -> tuple[subprocess.Popen, Path, dict, object]:
    sock_dir = Path(tempfile.mkdtemp(prefix=f"ur3_gold_rft_{champ['name']}_"))
    sock_path = sock_dir / "policy.sock"
    server_env = dict(os.environ)
    server_env.update({
        "CUDA_VISIBLE_DEVICES": GPU1_UUID,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": f"{ROOT}/third_party/ImageWAM/src:{ROOT}/third_party/flux2/src:{ROOT}/third_party/flux2",
    })
    server_cmd = [
        "taskset", "-c", SRV_CPUS,
        str(ROOT / ".venvs/imagewam/bin/python"), "-B", "-u",
        str(HERE / "ur3_imagewam_policy_server.py"),
        "--run-dir", str(champ["run_dir"]),
        "--checkpoint", str(champ["checkpoint"]),
        "--socket", str(sock_path),
        "--num-steps", str(num_steps),
        "--consensus-k", str(consensus_k),
        "--consensus-mode", str(consensus_mode),
        "--numa-node", str(NUMA_NODE),
    ]
    srv_log_path = out_dir / f"policy_server_{champ['name']}.log"
    srv_log = srv_log_path.open("a")
    srv = subprocess.Popen(
        server_cmd, cwd=ROOT, env=server_env, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True
    )
    ready_file = sock_dir / "ready.json"
    t_wait = time.monotonic()
    while not ready_file.is_file():
        if srv.poll() is not None:
            srv_log.close()
            raise RuntimeError(f"Policy server {champ['name']} exited ({srv.returncode}). Check {srv_log_path}")
        if time.monotonic() - t_wait > 600:
            try:
                os.killpg(srv.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            srv_log.close()
            raise TimeoutError(f"Policy server {champ['name']} timed out")
        time.sleep(1.0)
    ready_meta = read(ready_file)
    print(f"[server READY] {champ['name']} steady_ms={ready_meta['steady_infer_ms']} vram={ready_meta['peak_vram_gib']}GiB", flush=True)
    return srv, sock_path, ready_meta, srv_log


def stop_policy_server(srv: subprocess.Popen, sock_path: Path, srv_log) -> None:
    try:
        os.killpg(srv.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        srv.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass
    srv_log.close()
    shutil.rmtree(sock_path.parent, ignore_errors=True)


def run_one_draw(
    scene: dict,
    champ: dict,
    draw_idx: int,
    sock_path: Path,
    ready_meta: dict,
    out_dir: Path,
    kit_root: Path,
    base_entry: Path,
    rules: dict,
    ffmpeg_bin: str,
    sim_env: dict[str, str],
    delay_ticks: int,
    obs_cap_s: float,
    short_cov_min: float,
    long_cov_min: float,
    max_laydown_s: float,
    min_clearance_m: float,
) -> dict:
    seed = int(scene["seed"])
    kind = scene["garment_type"]
    case_dir = out_dir / "attempts" / f"slot{scene['slot_idx']:04d}_{kind}_{seed}_{champ['name']}_d{draw_idx}"
    meta_path = case_dir / "gold_meta.json"
    if meta_path.is_file():
        return read(meta_path)

    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    noise_seed = (int(scene["noise_seed_base"]) + draw_idx * 104729) & 0x7FFFFFFF
    exec_cfg = {
        "mode": "ur3_cas",
        "execute_steps": 5,
        "seam_frames": 8,
        "blend_shape": "cosine",
        "smooth_grippers": False,
        "expected_prompt": ready_meta["prompt"],
        "delays": [int(delay_ticks)] * 150,
    }
    exec_cfg_path = case_dir / "execution.json"
    write(exec_cfg_path, exec_cfg)

    kit = build_kit_args(kit_root, case_dir / "kit.log")
    # NOTE: Call run_with_ur3_cas.py + base_entry DIRECTLY (no run_recording_main_only.py!)
    # so all 3 cameras (main.mp4, wrist_left.mp4, wrist_right.mp4) are recorded!
    sim_args = [
        "taskset", "-c", SIM_CPUS,
        str(sim.ISAAC), "-u",
        str(PREV / "run_with_ur3_cas.py"), str(base_entry),
        "--viz", "kit", "--livestream", "0", "--device", "cuda:0", "--kit_args=" + kit,
        *scene["arguments"],
        "--out", str(case_dir),
        "--policy-socket", str(sock_path),
        "--policy-experiment", f"gold_rft_{champ['name']}",
        "--policy-checkpoint-step", "0",
        "--policy-model-kind", "full",
        "--policy-noise-seed", str(noise_seed),
    ]
    run_env = dict(sim_env)
    run_env["CUDA_VISIBLE_DEVICES"] = GPU1_UUID
    run_env["PYTHONPATH"] = f"{PREV}:{run_env.get('PYTHONPATH', '')}"
    run_env["UR3_EXECUTION_CONFIG"] = str(exec_cfg_path)

    t0 = time.monotonic()
    run_isaac(sim_args, run_env, case_dir / "run.log", timeout_s=600, socket_path=sock_path)
    wall_s = round(time.monotonic() - t0, 1)

    sc_policy = {**rules, "min_body_coverage": BODY_COVERAGE}
    res = score(case_dir, scene, sc_policy, observation_cap_s=obs_cap_s, include_endpoint_coverage=True)
    rep = read(case_dir / "report.json")
    attach = rep.get("attach_log", [])
    left_att = any(e["arm"] == "Left" and e["event"] == "attach" and e.get("nodes", 0) >= 3 for e in attach)
    right_att = any(e["arm"] == "Right" and e["event"] == "attach" and e.get("nodes", 0) >= 3 for e in attach)

    gc_path = case_dir / "gripper_clearance.npz"
    min_clr_m = None
    if gc_path.is_file():
        with np.load(gc_path, allow_pickle=False) as gc:
            min_clr_m = float(np.min(gc["clearance_m"]))

    t_laydown = compute_laydown_time(rep, case_dir)
    body_cov = float(res["endpoint_body_coverage"])
    whole_cov = float(res["endpoint_whole_coverage"])
    on_belt = float(res["endpoint_on_belt_fraction"])
    below_3cm = float(res["endpoint_below_3cm_fraction"])
    both_rel = bool(res["endpoint_both_released"])
    safety_stop = res["safety_stop"] is not None
    pass70 = bool(res["success"])
    cov_thresh = short_cov_min if kind == "short" else long_cov_min

    # Check Coverage-Reward Gold Gate BEFORE ffmpeg check (avoid wasting ffmpeg work on failures)
    reasons = []
    if body_cov < cov_thresh:
        reasons.append(f"body<{cov_thresh:.2f}({body_cov:.3f})")
    if safety_stop:
        reasons.append("safety_stop")
    if min_clr_m is None or min_clr_m < min_clearance_m:
        reasons.append(f"clr<{min_clearance_m*1000:.1f}mm({None if min_clr_m is None else round(min_clr_m*1000,1)})")
    if on_belt < 0.95:
        reasons.append(f"on_belt<{0.95}({on_belt:.3f})")
    if below_3cm < 0.90:
        reasons.append(f"below_3cm<{0.90}({below_3cm:.3f})")
    if not both_rel:
        reasons.append("not_both_released")
    if not (left_att and right_att):
        reasons.append(f"attach(L={left_att},R={right_att})")
    if t_laydown is None or t_laydown > max_laydown_s:
        reasons.append(f"t_laydown>{max_laydown_s}({t_laydown})")
    if not pass70:
        reasons.append("not_stable_pass70")

    media_ok = False
    n_frames = 0
    media_msg = "skipped_non_gold"
    if not reasons:
        media_ok, n_frames, media_msg = verify_3cam_and_joints(case_dir, ffmpeg_bin)
        if not media_ok:
            reasons.append(f"media:{media_msg}")

    is_gold = len(reasons) == 0
    if not is_gold:
        prune_non_gold_files(case_dir)
    else:
        # Ensure belt_start_state.npz is present inside the gold episode dir for LeRobot packer!
        dst_init = case_dir / "belt_start_state.npz"
        if not dst_init.is_file():
            shutil.copyfile(scene["initial_state"], dst_init)
        # Write body.json matching build_top_mixed_1269 schema
        write(case_dir / "body.json", {
            "body_coverage": round(body_cov, 6),
            "whole_coverage": round(whole_cov, 6),
            "done_s": round(float(t_laydown), 4) if t_laydown is not None else None,
            "stable_success_confirmation_s": res["stable_success_confirmation_s"],
            "on_belt_fraction": round(on_belt, 6),
            "below_3cm_fraction": round(below_3cm, 6),
            "min_gripper_clearance_m": round(float(min_clr_m), 6) if min_clr_m is not None else None,
        })

    rec = {
        "slot_idx": scene["slot_idx"],
        "seed": seed,
        "garment_type": kind,
        "garment_name": scene["garment_name"],
        "material": scene["material"],
        "champion": champ["name"],
        "draw_idx": draw_idx,
        "noise_seed": noise_seed,
        "is_gold": is_gold,
        "reject_reasons": reasons,
        "endpoint_body_coverage": round(body_cov, 4),
        "endpoint_whole_coverage": round(whole_cov, 4),
        "endpoint_on_belt_fraction": round(on_belt, 4),
        "endpoint_below_3cm_fraction": round(below_3cm, 4),
        "endpoint_both_released": both_rel,
        "left_attached": left_att,
        "right_attached": right_att,
        "safety_stop": safety_stop,
        "min_gripper_clearance_mm": round(min_clr_m * 1000.0, 2) if min_clr_m is not None else None,
        "t_laydown_s": round(float(t_laydown), 3) if t_laydown is not None else None,
        "stable_success_confirmation_s": res["stable_success_confirmation_s"],
        "pass70": pass70,
        "training_frames": n_frames,
        "media_ok": media_ok,
        "media_msg": media_msg,
        "cloth_position_sha256": scene["initial_position_sha256"],
        "initial_state": scene["initial_state"],
        "case_dir": str(case_dir),
        "wall_s": wall_s,
    }
    write(meta_path, rec)
    tag = "GOLD" if is_gold else "DROP"
    print(
        f"  [{tag} slot {scene['slot_idx']:04d} {seed} {scene['garment_name']}/{scene['material']} "
        f"{champ['name']}:d{draw_idx}] body={body_cov*100:.1f}% whole={whole_cov*100:.1f}% "
        f"clr={rec['min_gripper_clearance_mm']}mm t_lay={rec['t_laydown_s']}s pass70={pass70} "
        f"wall={wall_s}s {'' if is_gold else 'reasons=' + ','.join(reasons[:3])}",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start-slot", type=int, default=0)
    ap.add_argument("--num-scenes", type=int, default=10)
    ap.add_argument("--base-seed", type=int, default=2026113001)
    ap.add_argument("--champions", type=str, default="s12_35_65,soup3_50_50,polish_s800")
    ap.add_argument("--block-size", type=int, default=4, help="Consecutive scenes per champion before switching server")
    ap.add_argument("--draws-per-scene", type=int, default=2)
    ap.add_argument("--skip-second-draw-above", type=float, default=0.82,
                    help="If draw 0 is already GOLD with body_cov >= this value, skip draw 1 to save compute")
    ap.add_argument("--rescue-unsolved", action="store_true",
                    help="Cascade unsolved scenes in each block through the other champions (1 draw each, zero extra crumple gen)")
    ap.add_argument("--gen-only", action="store_true",
                    help="Generate and cache unscreened initial crumple states only (skip policy rollouts)")
    ap.add_argument("--short-cov-min", type=float, default=0.76)
    ap.add_argument("--long-cov-min", type=float, default=0.73)
    ap.add_argument("--max-laydown-s", type=float, default=5.5)
    ap.add_argument("--min-clearance-mm", type=float, default=8.0)
    ap.add_argument("--num-steps", type=int, default=4)
    ap.add_argument("--consensus-k", type=int, default=1)
    ap.add_argument("--consensus-mode", type=str, choices=("medoid", "medoid24", "cluster3"), default="medoid")
    ap.add_argument("--gpu-id", type=str, choices=("1", "2"), default="1")
    ap.add_argument("--cycle-mode", type=str, choices=("balanced", "long_boost"), default="balanced")
    ap.add_argument("--delay-ticks", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=8.5)
    ap.add_argument("--after", type=float, default=1.5)
    ap.add_argument("--policy-duration", type=float, default=7.0)
    ap.add_argument("--target-gold", type=int, default=0, help="Stop early once this many unique GOLD scenes are harvested (0=no early stop)")
    args = ap.parse_args()

    global GPU1_UUID, NUMA_NODE, SRV_CPUS, SIM_CPUS
    prof = GPU_PROFILES[args.gpu_id]
    GPU1_UUID = prof["uuid"]
    NUMA_NODE = int(prof["numa_node"])
    SRV_CPUS = prof["srv_cpus"]
    SIM_CPUS = prof["sim_cpus"]
    active_cycle = CYCLE_12_LONG_BOOST if args.cycle_mode == "long_boost" else CYCLE_12

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_dir = out_dir / "gold_episodes"
    gold_dir.mkdir(parents=True, exist_ok=True)
    kit_root = (HERE / prof["kit_dir"]).resolve()
    kit_root.mkdir(parents=True, exist_ok=True)

    champ_names = [c.strip() for c in args.champions.split(",") if c.strip()]
    for cn in champ_names:
        assert cn in CHAMPIONS, f"Unknown champion: {cn}"
        assert CHAMPIONS[cn]["checkpoint"].is_file(), f"Missing ckpt: {CHAMPIONS[cn]['checkpoint']}"

    check_gpu1_numa0_health()
    excluded_seeds, excluded_keys = collect_excluded_seeds_and_states()
    print(
        f"[anti-leakage] Loaded {len(excluded_seeds)} excluded seeds (incl. all 26 eval+blind & 1269 train) "
        f"and {len(excluded_keys)} excluded cloth states.",
        flush=True,
    )

    proto = read(BASE_EVAL / "protocol.json")
    base_entry = BASE_EVAL / "source/e15_env.py"
    ffmpeg_bin = proto["ffmpeg"]
    rules = read(ROOT / "eval/quality/policy.json")
    layout_path = (ROOT / "data/fast_manipulation/e15/e15_layout_camA2.json").resolve()
    home_path = (ROOT / "data/fast_manipulation/e15/e15_home.json").resolve()

    sim.OUT = out_dir / f"_sim_work_g{args.gpu_id}"
    sim.OUT.mkdir(parents=True, exist_ok=True)
    sim.PLAN = BASE_EVAL / "protocol.json"
    sim_env = sim.simulation_environment()
    sim_env["CUDA_VISIBLE_DEVICES"] = GPU1_UUID

    # Build slot schedule grouped in blocks per champion so we only load each server once per block
    slot_indices = list(range(args.start_slot, args.start_slot + args.num_scenes))
    blocks: list[tuple[str, list[int]]] = []
    for i in range(0, len(slot_indices), args.block_size):
        chunk = slot_indices[i : i + args.block_size]
        cname = champ_names[(i // args.block_size) % len(champ_names)]
        blocks.append((cname, chunk))

    all_attempts: list[dict] = []
    gold_by_seed: dict[int, dict] = {}

    # Reload existing gold manifest entries if resuming
    manifest_path = out_dir / "gold_rft_manifest.json"
    if manifest_path.is_file():
        prev_m = read(manifest_path)
        for g in prev_m.get("gold_episodes", []):
            gold_by_seed[int(g["seed"])] = g

    def save_manifest() -> None:
        golds = sorted(gold_by_seed.values(), key=lambda r: r["slot_idx"])
        n_short = sum(1 for g in golds if g["garment_type"] == "short")
        n_tl010 = sum(1 for g in golds if g["garment_name"] == "top_long_010")
        n_long0 = sum(1 for g in golds if g["garment_name"] == "long0")
        covs = [g["endpoint_body_coverage"] for g in golds]
        summary = {
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
            "attempts_this_run": len(all_attempts),
            "gold_total": len(golds),
            "gold_short": n_short,
            "gold_top_long_010": n_tl010,
            "gold_long0": n_long0,
            "gold_mean_body_cov": round(statistics.mean(covs), 4) if covs else None,
            "gold_min_body_cov": round(min(covs), 4) if covs else None,
            "gold_max_body_cov": round(max(covs), 4) if covs else None,
            "anti_leakage_overlap_26": 0,
            "gold_episodes": golds,
        }
        write(manifest_path, summary)

    def register_gold(sc: dict, rec: dict) -> None:
        seed = int(rec["seed"])
        prev = gold_by_seed.get(seed)
        if prev is not None and prev["endpoint_body_coverage"] >= rec["endpoint_body_coverage"]:
            if prev["case_dir"] != rec["case_dir"]:
                prune_non_gold_files(Path(rec["case_dir"]))
            return
        if prev is not None and prev["case_dir"] != rec["case_dir"]:
            prune_non_gold_files(Path(prev["case_dir"]))
            old_link = gold_dir / f"slot{sc['slot_idx']:04d}_{sc['garment_type']}_{seed}_{prev['champion']}_d{prev['draw_idx']}"
            if old_link.is_symlink() or old_link.exists():
                old_link.unlink()
        link = gold_dir / f"slot{sc['slot_idx']:04d}_{sc['garment_type']}_{seed}_{rec['champion']}_d{rec['draw_idx']}"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path(rec["case_dir"]).resolve())
        gold_by_seed[seed] = rec

    t_start = time.monotonic()
    for cname, chunk in blocks:
        if args.target_gold > 0 and len(gold_by_seed) >= args.target_gold:
            print(f"[DONE] Reached target_gold={args.target_gold}!", flush=True)
            break

        # First generate/load initial states for this block BEFORE starting policy server (keeps VRAM ultra-clean)
        block_scenes = []
        pause_flag = out_dir / "PAUSE_NOW"
        if pause_flag.is_file():
            print(f"[PAUSED] Found {pause_flag} before block start; exiting cleanly.", flush=True)
            break
        for slot_idx in chunk:
            if pause_flag.is_file():
                print(f"[PAUSED] Found {pause_flag} during scene gen; exiting cleanly.", flush=True)
                break
            spec = active_cycle[slot_idx % len(active_cycle)]
            base_seed = args.base_seed + slot_idx
            sc = ensure_scene_initial_state(
                slot_idx, base_seed, spec, out_dir, kit_root, base_entry,
                layout_path, home_path, sim_env, excluded_seeds, excluded_keys,
                seconds=args.seconds, after=args.after, policy_duration=args.policy_duration,
            )
            block_scenes.append(sc)
        if pause_flag.is_file():
            break
        if args.gen_only:
            continue

        # Build champion pass sequence for this block
        pass_champs = [cname]
        if args.rescue_unsolved:
            pass_champs.extend([c for c in champ_names if c != cname])

        for p_idx, pass_cname in enumerate(pass_champs):
            if args.target_gold > 0 and len(gold_by_seed) >= args.target_gold:
                break
            pending_scenes = [sc for sc in block_scenes if int(sc["seed"]) not in gold_by_seed]
            if not pending_scenes:
                break
            n_draws = args.draws_per_scene if p_idx == 0 else 1
            champ = CHAMPIONS[pass_cname]
            print(
                f"[block pass {p_idx + 1}/{len(pass_champs)}] champion={pass_cname} "
                f"pending={len(pending_scenes)}/{len(block_scenes)} draws={n_draws}",
                flush=True,
            )
            srv, sock_path, ready_meta, srv_log = start_policy_server(
                champ, out_dir, args.num_steps, args.consensus_k, args.consensus_mode
            )
            try:
                for sc in pending_scenes:
                    if args.target_gold > 0 and len(gold_by_seed) >= args.target_gold:
                        break
                    for d_idx in range(n_draws):
                        rec = run_one_draw(
                            sc, champ, d_idx, sock_path, ready_meta, out_dir, kit_root, base_entry,
                            rules, ffmpeg_bin, sim_env, delay_ticks=args.delay_ticks,
                            obs_cap_s=min(base_eval.OBSERVATION_CAP_S, args.seconds),
                            short_cov_min=args.short_cov_min, long_cov_min=args.long_cov_min,
                            max_laydown_s=args.max_laydown_s, min_clearance_m=args.min_clearance_mm / 1000.0,
                        )
                        all_attempts.append(rec)
                        if rec["is_gold"]:
                            register_gold(sc, rec)
                            if d_idx == 0 and rec["endpoint_body_coverage"] >= args.skip_second_draw_above:
                                break
                    save_manifest()
            finally:
                stop_policy_server(srv, sock_path, srv_log)

    final_m = read(manifest_path) if manifest_path.is_file() else {"gold_total": 0}
    print(
        f"GOLD_RFT_COMPLETE gold={final_m.get('gold_total')} "
        f"(short={final_m.get('gold_short')}, tl010={final_m.get('gold_top_long_010')}, long0={final_m.get('gold_long0')}) "
        f"mean_cov={final_m.get('gold_mean_body_cov')} elapsed={final_m.get('elapsed_min')}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
