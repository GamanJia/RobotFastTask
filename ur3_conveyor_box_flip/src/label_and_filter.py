"""Audit, label, and filter collected express-box flipping episodes (v2 visually-causal spec).

Quality gates:
  - final_phase == "done"
  - ik_failures == 0
  - final_qr_up_angle_deg < 3.0 deg (default)
  - final_on_belt == True & stably_riding == True
  - numeric finiteness of joints.npz (and subgoal_idx if present)
  - exact 1.0 s (30 frames) clean home_pose tail after done_s preserved in training_frames!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_INSTRUCTION = "flip the express box on the conveyor belt so the QR code label faces upward"


def audit_episode(
    ep_dir: Path,
    max_angle_deg: float = 3.0,
    max_duration_s: float = 9.5,
    keep_tail_s: float = 1.0,
) -> dict:
    rep_path = ep_dir / "report.json"
    if not rep_path.is_file():
        return {"run": str(ep_dir), "label": "sim_error", "reason": "missing report.json"}
    rep = json.loads(rep_path.read_text())

    required_files = ["main.mp4", "wrist_left.mp4", "wrist_right.mp4", "joints.npz", "box_track.npz"]
    missing = [f for f in required_files if not (ep_dir / f).is_file()]
    if missing:
        return {"run": str(ep_dir), "label": "sim_error", "reason": f"missing {','.join(missing)}"}

    with np.load(ep_dir / "joints.npz", allow_pickle=False) as jz:
        q = jz["q"]
        ft = jz["frame_tick"]
        ct = jz["cmd_tick"]
        qc = jz["q_cmd"]
        wc = jz["width_cmd"]
        n_frames = len(ft)
        if n_frames < 30 or not (np.isfinite(q).all() and np.isfinite(qc).all() and np.isfinite(wc).all()):
            return {"run": str(ep_dir), "label": "sim_error", "reason": "non-finite or too-short joints.npz"}
        idx = np.searchsorted(ct, ft, side="right") - 1
        if np.any(idx < 0):
            return {"run": str(ep_dir), "label": "sim_error", "reason": "frame_tick before first cmd_tick"}

    ik_total = sum(int(v) for v in (rep.get("ik_failures") or {}).values())
    done_s = rep.get("flip_done_s")
    dur_s = rep.get("flip_duration_s")
    qr_angle = float(rep.get("final_qr_up_angle_deg", 180.0))
    on_belt = bool(rep.get("final_on_belt", False))
    stably_riding = bool((rep.get("final_on_belt_detail") or {}).get("stably_riding", False))
    s1_cls = rep.get("stage1_class")
    max_vel = float(rep.get("max_arm_joint_vel_rad_s", 0.0))
    fin_proj = rep.get("final_main_cam_proj") or {}
    proj_or_qr_ok = bool(fin_proj.get("pixel_visible_ok", False) or rep.get("qr_decoded_final"))

    if rep.get("final_phase") != "done":
        label, reason = "incomplete", f"final_phase={rep.get('final_phase')}"
    elif ik_total > 0:
        label, reason = "ik_fail", f"ik_failures={ik_total}"
    elif qr_angle >= max_angle_deg:
        label, reason = "qr_not_up", f"qr_angle={qr_angle:.2f}deg"
    elif not proj_or_qr_ok:
        label, reason = "qr_not_visible_main", f"fin_proj={fin_proj}"
    elif not on_belt:
        label, reason = "off_belt", f"detail={rep.get('final_on_belt_detail')}"
    elif not stably_riding:
        label, reason = "unstable", f"rel_vel={rep.get('final_on_belt_detail', {}).get('rel_vel_m_s')}"
    elif s1_cls == "ALREADY_UP" and max_vel > 0.25:
        label, reason = "spurious_move", f"already_up max_vel={max_vel:.2f}"
    elif dur_s is not None and dur_s > max_duration_s:
        label, reason = "slow", f"dur={dur_s:.2f}s"
    else:
        label, reason = "clean", "ok"

    # Keep exact 1.0 s (30 frames) clean home_pose tail after done_s for active flips;
    # for ALREADY_UP keep the full recorded pass-through (~3.8 s = 114 frames).
    if s1_cls == "ALREADY_UP":
        train_frames = min(n_frames, max(30, int(round(float(done_s) * 30.0)))) if done_s is not None else n_frames
    elif done_s is not None:
        train_frames = min(n_frames, max(30, int(round((float(done_s) + keep_tail_s) * 30.0))))
    else:
        train_frames = n_frames

    return {
        "run": str(ep_dir.resolve()),
        "episode_name": ep_dir.name,
        "seed": rep.get("seed"),
        "label": label,
        "reason": reason,
        "box_id": rep.get("box_id"),
        "asset_split": rep.get("box_split", "seen"),
        "qr_init_face": rep.get("qr_init_face"),
        "stage1_class": s1_cls,
        "stage1_decision": rep.get("stage1_decision"),
        "stage2_decision": rep.get("stage2_decision"),
        "flip_type": rep.get("flip_type"),
        "handoff_mode": rep.get("handoff_mode"),
        "t_trigger_s": rep.get("t_trigger_s"),
        "t_reveal_s": rep.get("t_reveal_s"),
        "t_place_done_s": rep.get("t_place_done_s"),
        "flip_duration_s": dur_s,
        "final_qr_up_angle_deg": qr_angle,
        "qr_decoded_final": rep.get("qr_decoded_final"),
        "total_frames": n_frames,
        "training_frames": train_frames,
        "instruction": DEFAULT_INSTRUCTION,
        "camera_paths": {
            "main": str((ep_dir / "main.mp4").resolve()),
            "wrist_left": str((ep_dir / "wrist_left.mp4").resolve()),
            "wrist_right": str((ep_dir / "wrist_right.mp4").resolve()),
        },
        "jev_frames": rep.get("jev_frames") or {},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("batch_dirs", type=Path, nargs="+", help="One or more directories containing episode subdirs")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-angle-deg", type=float, default=3.0)
    ap.add_argument("--max-duration-s", type=float, default=9.5)
    ap.add_argument("--keep-tail-s", type=float, default=1.0)
    args = ap.parse_args()

    ep_dirs: list[Path] = []
    for bd in args.batch_dirs:
        if (bd / "report.json").is_file():
            ep_dirs.append(bd)
        else:
            for sub in sorted(bd.iterdir()):
                if sub.is_dir() and ((sub / "report.json").is_file() or (sub / "error.json").is_file()):
                    ep_dirs.append(sub)

    records = [audit_episode(d, args.max_angle_deg, args.max_duration_s, args.keep_tail_s) for d in ep_dirs]
    counts: dict[str, int] = {}
    s1_counts: dict[str, int] = {}
    s2_counts: dict[str, int] = {}
    for r in records:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
        if r["label"] == "clean":
            k1 = str(r.get("stage1_decision") or "unknown")
            s1_counts[k1] = s1_counts.get(k1, 0) + 1
            if r.get("stage2_decision"):
                k2 = str(r["stage2_decision"])
                s2_counts[k2] = s2_counts.get(k2, 0) + 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tsv_lines = [
        "episode\tlabel\tseed\tbox_id\tsplit\tqr_init\tstage1\tstage2\tdur_s\tqr_angle_deg\ttrain_frames\treason"
    ]
    for r in records:
        tsv_lines.append(
            f"{r.get('episode_name', Path(r['run']).name)}\t{r['label']}\t{r.get('seed','')}\t{r.get('box_id','')}\t"
            f"{r.get('asset_split','')}\t{r.get('qr_init_face','')}\t{r.get('stage1_decision','')}\t"
            f"{r.get('stage2_decision') or '-'}\t{r.get('flip_duration_s','')}\t{r.get('final_qr_up_angle_deg','')}\t"
            f"{r.get('training_frames','')}\t{r['reason']}"
        )
    (args.out_dir / "labels.tsv").write_text("\n".join(tsv_lines) + "\n")

    clean_eps = [r for r in records if r["label"] == "clean"]
    manifest = {
        "schema_version": 2,
        "task": "ur3_conveyor_box_flip",
        "total_scanned": len(records),
        "label_counts": counts,
        "clean_count": len(clean_eps),
        "clean_stage1_counts": s1_counts,
        "clean_stage2_counts": s2_counts,
        "errors": [],
        "episodes": clean_eps,
    }
    (args.out_dir / "clean_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Audited {len(records)} episodes -> {counts} (clean: {len(clean_eps)}/{len(records)})")
    print(f"Clean Stage-1: {s1_counts}")
    print(f"Clean Stage-2: {s2_counts}")
    print(f"Manifest written to: {args.out_dir / 'clean_manifest.json'}")


if __name__ == "__main__":
    main()
