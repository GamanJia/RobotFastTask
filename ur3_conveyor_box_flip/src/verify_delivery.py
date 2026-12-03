"""End-to-end QA, video integrity (`ffmpeg -xerror`), schema, fluidity, and anti-leakage verification."""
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

    # Spot-check 12 frames across dataset (start, mid, end)
    idxs = sorted({0, 1, len(ds) // 4, len(ds) // 2, (3 * len(ds)) // 4, len(ds) - 1})
    sample_checks = []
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
            # LeRobot returns CHW float32 tensor in [0, 1]
            assert img.ndim == 3 and np.isfinite(img).all(), f"Bad img {cam} at {i}"
            assert tuple(img.shape[1:]) == exp_hw or tuple(img.shape[:2]) == exp_hw, f"Bad shape {cam}: {img.shape}"
        sg = item.get("subgoal_prompt")
        tk = item.get("task")
        if sg is not None:
            subgoals_seen.add(str(sg))
        if tk is not None:
            tasks_seen.add(str(tk))
        sample_checks.append({"idx": int(i), "state_ok": True, "action_ok": True, "subgoal": str(sg)})

    # Fluidity & velocity analysis across all exported episodes
    act_durs = []
    up_durs = []
    idle_ratios_active = []
    max_joint_vels = []
    tail_frame_counts = []
    for ep in src_eps:
        ep_dir = Path(ep["run"])
        n = int(ep["training_frames"])
        with np.load(ep_dir / "joints.npz", allow_pickle=False) as z:
            q = z["q"][:n, :, :6]  # (n, 2, 6)
        dq = np.linalg.norm(np.diff(q, axis=0), axis=(1, 2)) * 30.0  # rad/s combined arm speed
        if len(dq) > 0:
            max_joint_vels.append(float(np.max(np.abs(np.diff(q, axis=0)) * 30.0)))
        if ep.get("stage1_class") == "ALREADY_UP":
            up_durs.append(float(ep.get("flip_duration_s") or (n / 30.0)))
        else:
            dur = float(ep.get("flip_duration_s") or 0.0)
            act_durs.append(dur)
            # Exclude exact 1.0s (30-frame) static home tail when measuring active motion continuity!
            active_n = max(1, n - 30)
            dq_act = dq[: max(1, active_n - 1)]
            idle_ratios_active.append(float(np.mean(dq_act < 0.05)))
            tail_frame_counts.append(n - int(round(float(ep.get("flip_duration_s") or 0.0) * 30.0)))

    return {
        "num_episodes": int(ds.num_episodes),
        "num_frames": int(len(ds)),
        "fps": int(info["fps"]),
        "codebase_version": info.get("codebase_version"),
        "features": list(info["features"].keys()),
        "subgoals_sampled": sorted(subgoals_seen),
        "tasks_sampled": sorted(tasks_seen),
        "spot_checks_passed": len(sample_checks),
        "fluidity_metrics": {
            "active_flip_count": len(act_durs),
            "active_flip_mean_dur_s": round(float(np.mean(act_durs)), 3) if act_durs else None,
            "active_flip_p95_dur_s": round(float(np.percentile(act_durs, 95)), 3) if act_durs else None,
            "active_flip_mean_idle_ratio_excl_tail": round(float(np.mean(idle_ratios_active)), 4) if idle_ratios_active else None,
            "already_up_count": len(up_durs),
            "already_up_mean_dur_s": round(float(np.mean(up_durs)), 3) if up_durs else None,
            "max_observed_joint_vel_rad_s": round(float(np.max(max_joint_vels)), 3) if max_joint_vels else None,
        },
        "source_episodes": src_eps,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-dir", type=Path, required=True)
    ap.add_argument("--repo-id", default="local/ur3_conveyor_box_flip_600")
    ap.add_argument("--jev-dir", type=Path, required=True)
    ap.add_argument("--dev-seen-manifest", type=Path, required=True)
    ap.add_argument("--blind-unseen-manifest", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, required=True)
    ap.add_argument("--out-report", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    catalog = json.loads(args.catalog.read_text())
    seen_ids = set(catalog["seen_ids"])
    unseen_ids = set(catalog["unseen_ids"])

    # 1. Verify LeRobot v2.1 load-back & fluidity
    print("[1/4] Verifying LeRobot v2.1 dataset load-back & fluidity...", flush=True)
    lr_res = verify_lerobot_dataset(args.lerobot_dir, args.repo_id)
    train_eps = lr_res.pop("source_episodes")

    # 2. Verify ALL exported MP4 videos with ffmpeg -v error -xerror
    mp4s = sorted(args.lerobot_dir.rglob("*.mp4"))
    print(f"[2/4] Running ffmpeg -xerror across {len(mp4s)} LeRobot MP4 videos ({args.workers} workers)...", flush=True)
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    bad_videos = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(check_mp4_ffmpeg, ffmpeg_bin, p) for p in mp4s]
        for fut in concurrent.futures.as_completed(futs):
            path_s, ok, err = fut.result()
            if not ok:
                bad_videos.append({"path": path_s, "error": err})
    print(f"      MP4 check: {len(mp4s) - len(bad_videos)}/{len(mp4s)} passed (corrupt={len(bad_videos)})", flush=True)

    # 3. Verify Visual Jev dataset annotations & file existence
    print("[3/4] Verifying Visual Jev dataset...", flush=True)
    ann_path = args.jev_dir / "jev_annotations.jsonl"
    jev_lines = [json.loads(ln) for ln in ann_path.read_text().splitlines() if ln.strip()]
    jev_missing = 0
    jev_phase_counts: dict[str, int] = {}
    jev_seeds = set()
    jev_boxes = set()
    for r in jev_lines:
        ph = str(r.get("phase"))
        sub = r.get("stage1_decision") or r.get("stage2_decision") or f"is_done={r.get('is_done')}"
        k = f"{ph}:{sub}"
        jev_phase_counts[k] = jev_phase_counts.get(k, 0) + 1
        if r.get("seed") is not None:
            jev_seeds.add(int(r["seed"]))
        if r.get("box_id") is not None:
            jev_boxes.add(str(r["box_id"]))
        for ck, rel in (r.get("images") or {}).items():
            p = Path(rel)
            if not p.is_absolute():
                p = args.jev_dir / p
            if not p.is_file() or p.stat().st_size == 0:
                jev_missing += 1

    # 4. Zero-leakage seed & box-split audit across train, dev_seen_20, blind_unseen_16, Jev
    print("[4/4] Running zero-leakage seed & asset-split audit...", flush=True)
    dev_eps = json.loads(args.dev_seen_manifest.read_text())["episodes"]
    unseen_eps = json.loads(args.blind_unseen_manifest.read_text())["episodes"]

    train_seeds = {int(e["seed"]) for e in train_eps}
    dev_seeds = {int(e["seed"]) for e in dev_eps}
    unseen_seeds = {int(e["seed"]) for e in unseen_eps}
    train_boxes = {str(e["box_id"]) for e in train_eps}
    dev_boxes = {str(e["box_id"]) for e in dev_eps}
    unseen_boxes = {str(e["box_id"]) for e in unseen_eps}

    train_s1_counts: dict[str, int] = {}
    train_s2_counts: dict[str, int] = {}
    train_bucket_counts: dict[str, int] = {}
    for e in train_eps:
        s1 = str(e.get("stage1_decision"))
        train_s1_counts[s1] = train_s1_counts.get(s1, 0) + 1
        if e.get("stage2_decision"):
            s2 = str(e["stage2_decision"])
            train_s2_counts[s2] = train_s2_counts.get(s2, 0) + 1
        cls = str(e.get("stage1_class"))
        if cls == "OCCLUDED":
            bk = "OCCLUDED_BOTTOM" if e.get("qr_init_face") == "bottom" else "OCCLUDED_SIDE"
        else:
            bk = cls
        train_bucket_counts[bk] = train_bucket_counts.get(bk, 0) + 1

    leakage_audit = {
        "train_count": len(train_eps),
        "train_unique_seeds": len(train_seeds),
        "dev_seen_count": len(dev_eps),
        "blind_unseen_count": len(unseen_eps),
        "overlap_train_dev_seeds": sorted(train_seeds & dev_seeds),
        "overlap_train_unseen_seeds": sorted(train_seeds & unseen_seeds),
        "overlap_dev_unseen_seeds": sorted(dev_seeds & unseen_seeds),
        "overlap_jev_eval_seeds": sorted(jev_seeds & (dev_seeds | unseen_seeds)),
        "train_unseen_boxes_found": sorted(train_boxes & unseen_ids),
        "jev_unseen_boxes_found": sorted(jev_boxes & unseen_ids),
        "dev_unseen_boxes_found": sorted(dev_boxes & unseen_ids),
        "blind_seen_boxes_found": sorted(unseen_boxes & seen_ids),
        "zero_leakage_pass": (
            len(train_seeds & dev_seeds) == 0
            and len(train_seeds & unseen_seeds) == 0
            and len(dev_seeds & unseen_seeds) == 0
            and len(jev_seeds & (dev_seeds | unseen_seeds)) == 0
            and len(train_boxes & unseen_ids) == 0
            and len(jev_boxes & unseen_ids) == 0
            and len(unseen_boxes & seen_ids) == 0
        ),
    }

    report = {
        "lerobot_v21": lr_res,
        "train_bucket_counts": train_bucket_counts,
        "train_stage1_counts": train_s1_counts,
        "train_stage2_counts": train_s2_counts,
        "ffmpeg_video_audit": {
            "total_mp4": len(mp4s),
            "passed_mp4": len(mp4s) - len(bad_videos),
            "corrupt_mp4": len(bad_videos),
            "bad_samples": bad_videos[:20],
        },
        "jev_dataset_audit": {
            "total_annotations": len(jev_lines),
            "missing_image_files": jev_missing,
            "counts": jev_phase_counts,
        },
        "anti_leakage_audit": leakage_audit,
        "overall_pass": bool(
            lr_res["num_episodes"] == 600
            and len(bad_videos) == 0
            and jev_missing == 0
            and leakage_audit["zero_leakage_pass"]
        ),
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("\n=== QA SUMMARY ===")
    print(json.dumps({
        "overall_pass": report["overall_pass"],
        "lerobot_episodes": report["lerobot_v21"]["num_episodes"],
        "lerobot_frames": report["lerobot_v21"]["num_frames"],
        "buckets": train_bucket_counts,
        "ffmpeg_ok": f"{report['ffmpeg_video_audit']['passed_mp4']}/{report['ffmpeg_video_audit']['total_mp4']}",
        "jev_total": report["jev_dataset_audit"]["total_annotations"],
        "jev_missing_imgs": jev_missing,
        "zero_leakage_pass": leakage_audit["zero_leakage_pass"],
        "fluidity": lr_res["fluidity_metrics"],
    }, indent=2, ensure_ascii=False))
    if not report["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
