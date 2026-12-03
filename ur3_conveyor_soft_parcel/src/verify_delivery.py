"""End-to-end QA, video integrity (`ffmpeg -xerror`), FEM deformation stats, and anti-leakage verification."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np


def check_mp4_ffmpeg(ffmpeg_bin: str, mp4_path: Path) -> tuple[str, bool, str]:
    cmd = [ffmpeg_bin, "-v", "error", "-xerror", "-i", str(mp4_path), "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    ok = proc.returncode == 0 and proc.stderr.strip() == ""
    return str(mp4_path), ok, proc.stderr.strip()[:300]


def verify_lerobot_dataset(ds_dir: Path, repo_id: str) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id=repo_id, root=ds_dir, video_backend="pyav")
    info = json.loads((ds_dir / "meta" / "info.json").read_text())
    src_eps = json.loads((ds_dir / "meta" / "source_episodes.json").read_text())

    idxs = sorted({0, 1, len(ds) // 4, len(ds) // 2, (3 * len(ds)) // 4, len(ds) - 1})
    subgoals_seen = set()
    tasks_seen = set()
    for i in idxs:
        item = ds[int(i)]
        st = np.asarray(item["observation.state"], dtype=np.float32)
        ac = np.asarray(item["action"], dtype=np.float32)
        assert st.shape == (14,) and np.isfinite(st).all(), f"Bad state at {i}"
        assert ac.shape == (14,) and np.isfinite(ac).all(), f"Bad action at {i}"
        for cam, exp_hw in (("main", (480, 640)), ("wrist_left", (240, 320)), ("wrist_right", (240, 320))):
            img = np.asarray(item[f"observation.images.{cam}"])
            assert img.ndim == 3 and np.isfinite(img).all(), f"Bad img {cam} at {i}"
            assert tuple(img.shape[1:]) == exp_hw or tuple(img.shape[:2]) == exp_hw, f"Bad shape {cam}: {img.shape}"
        if item.get("subgoal_prompt") is not None:
            subgoals_seen.add(str(item["subgoal_prompt"]))
        if item.get("task") is not None:
            tasks_seen.add(str(item["task"]))

    act_durs, up_durs, idle_ratios, max_vels, max_defs, fin_angs = [], [], [], [], [], []
    for ep in src_eps:
        ep_dir = Path(ep["run"])
        n = int(ep["training_frames"])
        with np.load(ep_dir / "joints.npz", allow_pickle=False) as z:
            q = z["q"][:n, :, :6]
        dq = np.linalg.norm(np.diff(q, axis=0), axis=(1, 2)) * 30.0
        if len(dq) > 0:
            max_vels.append(float(np.max(np.abs(np.diff(q, axis=0)) * 30.0)))
        fin_angs.append(float(ep.get("final_label_up_angle_deg", 0.0)))
        if ep.get("stage1_decision") == "ALREADY_UP":
            up_durs.append(float(ep.get("flip_duration_s") or (n / 30.0)))
        else:
            act_durs.append(float(ep.get("flip_duration_s") or 0.0))
            if ep.get("max_rms_deform_mm") is not None:
                max_defs.append(float(ep["max_rms_deform_mm"]))
            active_n = max(1, n - 30)
            dq_act = dq[: max(1, active_n - 1)]
            idle_ratios.append(float(np.mean(dq_act < 0.05)))

    return {
        "num_episodes": int(ds.num_episodes),
        "num_frames": int(len(ds)),
        "fps": int(info["fps"]),
        "codebase_version": info.get("codebase_version"),
        "features": list(info["features"].keys()),
        "subgoals_sampled": sorted(subgoals_seen),
        "tasks_sampled": sorted(tasks_seen),
        "spot_checks_passed": len(idxs),
        "fluidity_and_fem_metrics": {
            "active_flip_count": len(act_durs),
            "active_flip_mean_dur_s": round(float(np.mean(act_durs)), 3) if act_durs else None,
            "active_flip_p95_dur_s": round(float(np.percentile(act_durs, 95)), 3) if act_durs else None,
            "active_flip_mean_idle_ratio_excl_tail": round(float(np.mean(idle_ratios)), 4) if idle_ratios else None,
            "already_up_count": len(up_durs),
            "already_up_mean_dur_s": round(float(np.mean(up_durs)), 3) if up_durs else None,
            "mean_final_label_tilt_deg": round(float(np.mean(fin_angs)), 3) if fin_angs else None,
            "max_final_label_tilt_deg": round(float(np.max(fin_angs)), 2) if fin_angs else None,
            "active_flip_mean_max_rms_deform_mm": round(float(np.mean(max_defs)), 2) if max_defs else None,
            "max_observed_joint_vel_rad_s": round(float(np.max(max_vels)), 3) if max_vels else None,
        },
        "source_episodes": src_eps,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-dir", type=Path, required=True)
    ap.add_argument("--repo-id", default="local/ur3_conveyor_soft_parcel_600")
    ap.add_argument("--jev-dir", type=Path, required=True)
    ap.add_argument("--dev-seen-manifest", type=Path, required=True)
    ap.add_argument("--blind-unseen-manifest", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, required=True)
    ap.add_argument("--out-report", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    catalog = json.loads(args.catalog.read_text())
    seen_ids = set(catalog["seen_ids"])
    unseen_ids = set(catalog["unseen_ids"])

    print("[1/4] Verifying LeRobot v2.1 load-back, fluidity & FEM deformation telemetry...", flush=True)
    lr_res = verify_lerobot_dataset(args.lerobot_dir, args.repo_id)
    train_eps = lr_res.pop("source_episodes")

    mp4s = sorted(args.lerobot_dir.rglob("*.mp4"))
    print(f"[2/4] Running ffmpeg -xerror across {len(mp4s)} LeRobot MP4 videos ({args.workers} workers)...", flush=True)
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    bad_videos = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for path_s, ok, err in ex.map(lambda p: check_mp4_ffmpeg(ffmpeg_bin, p), mp4s):
            if not ok:
                bad_videos.append({"path": path_s, "error": err})
    print(f"      MP4 check: {len(mp4s) - len(bad_videos)}/{len(mp4s)} passed (corrupt={len(bad_videos)})", flush=True)

    print("[3/4] Verifying Visual Jev dataset...", flush=True)
    ann_path = args.jev_dir / "jev_annotations.jsonl"
    jev_lines = [json.loads(ln) for ln in ann_path.read_text().splitlines() if ln.strip()]
    jev_missing = 0
    jev_counts: dict[str, int] = {}
    jev_seeds = set()
    jev_pouches = set()
    for r in jev_lines:
        ph = str(r.get("phase"))
        sub = r.get("stage1_decision") or f"is_done={r.get('is_done')}"
        k = f"{ph}:{sub}"
        jev_counts[k] = jev_counts.get(k, 0) + 1
        if r.get("seed") is not None:
            jev_seeds.add(int(r["seed"]))
        if r.get("pouch_id") is not None:
            jev_pouches.add(str(r["pouch_id"]))
        for _, rel in (r.get("images") or {}).items():
            p = Path(rel)
            if not p.is_absolute():
                p = args.jev_dir / p
            if not p.is_file() or p.stat().st_size == 0:
                jev_missing += 1

    print("[4/4] Running zero-leakage seed & asset-split audit...", flush=True)
    dev_eps = json.loads(args.dev_seen_manifest.read_text())["episodes"]
    unseen_eps = json.loads(args.blind_unseen_manifest.read_text())["episodes"]

    train_seeds = {int(e["seed"]) for e in train_eps}
    dev_seeds = {int(e["seed"]) for e in dev_eps}
    unseen_seeds = {int(e["seed"]) for e in unseen_eps}
    train_pouches = {str(e["pouch_id"]) for e in train_eps}
    dev_pouches = {str(e["pouch_id"]) for e in dev_eps}
    unseen_pouches = {str(e["pouch_id"]) for e in unseen_eps}

    dec_counts: dict[str, int] = {}
    for e in train_eps:
        k = str(e.get("stage1_decision"))
        dec_counts[k] = dec_counts.get(k, 0) + 1

    leakage = {
        "train_count": len(train_eps),
        "train_unique_seeds": len(train_seeds),
        "dev_seen_count": len(dev_eps),
        "blind_unseen_count": len(unseen_eps),
        "overlap_train_dev_seeds": sorted(train_seeds & dev_seeds),
        "overlap_train_unseen_seeds": sorted(train_seeds & unseen_seeds),
        "overlap_dev_unseen_seeds": sorted(dev_seeds & unseen_seeds),
        "overlap_jev_eval_seeds": sorted(jev_seeds & (dev_seeds | unseen_seeds)),
        "train_unseen_pouches_found": sorted(train_pouches & unseen_ids),
        "jev_unseen_pouches_found": sorted(jev_pouches & unseen_ids),
        "dev_unseen_pouches_found": sorted(dev_pouches & unseen_ids),
        "blind_seen_pouches_found": sorted(unseen_pouches & seen_ids),
        "zero_leakage_pass": (
            len(train_seeds & dev_seeds) == 0
            and len(train_seeds & unseen_seeds) == 0
            and len(dev_seeds & unseen_seeds) == 0
            and len(jev_seeds & (dev_seeds | unseen_seeds)) == 0
            and len(train_pouches & unseen_ids) == 0
            and len(jev_pouches & unseen_ids) == 0
            and len(unseen_pouches & seen_ids) == 0
        ),
    }

    report = {
        "lerobot_v21": lr_res,
        "train_decision_counts": dec_counts,
        "ffmpeg_video_audit": {
            "total_mp4": len(mp4s),
            "passed_mp4": len(mp4s) - len(bad_videos),
            "corrupt_mp4": len(bad_videos),
            "bad_samples": bad_videos[:20],
        },
        "jev_dataset_audit": {
            "total_annotations": len(jev_lines),
            "missing_image_files": jev_missing,
            "counts": jev_counts,
        },
        "anti_leakage_audit": leakage,
        "overall_pass": bool(
            lr_res["num_episodes"] == 600
            and len(bad_videos) == 0
            and jev_missing == 0
            and leakage["zero_leakage_pass"]
        ),
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SOFT PARCEL QA SUMMARY ===")
    print(json.dumps({
        "overall_pass": report["overall_pass"],
        "lerobot_episodes": lr_res["num_episodes"],
        "lerobot_frames": lr_res["num_frames"],
        "decisions": dec_counts,
        "ffmpeg_ok": f"{report['ffmpeg_video_audit']['passed_mp4']}/{report['ffmpeg_video_audit']['total_mp4']}",
        "jev_total": len(jev_lines),
        "jev_missing_imgs": jev_missing,
        "zero_leakage_pass": leakage["zero_leakage_pass"],
        "metrics": lr_res["fluidity_and_fem_metrics"],
    }, indent=2, ensure_ascii=False))
    if not report["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
