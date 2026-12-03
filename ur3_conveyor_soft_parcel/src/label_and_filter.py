"""Audit, label, and filter collected FEM soft-pouch episodes with strict physics & visibility gates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_INSTRUCTION = "flip the soft courier pouch on the conveyor belt so the shipping label faces upward"


def audit_episode(
    ep_dir: Path,
    max_angle_deg: float = 6.0,
    max_duration_s: float = 9.0,
    keep_tail_s: float = 1.0,
) -> dict:
    rep_path = ep_dir / "report.json"
    if not rep_path.is_file():
        return {"run": str(ep_dir), "label": "sim_error", "reason": "missing report.json"}
    rep = json.loads(rep_path.read_text())

    required = ["main.mp4", "wrist_left.mp4", "wrist_right.mp4", "joints.npz", "pouch_track.npz"]
    missing = [f for f in required if not (ep_dir / f).is_file()]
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
    lbl_ang = float(rep.get("final_label_up_angle_deg", 180.0))
    on_belt = bool(rep.get("final_on_belt", False))
    stably_riding = bool((rep.get("final_on_belt_detail") or {}).get("stably_riding", False))
    dec = rep.get("stage1_decision")
    max_vel = float(rep.get("max_arm_joint_vel_rad_s", 0.0))
    fin_proj = rep.get("final_main_cam_proj") or {}
    proj_ok = bool(fin_proj.get("pixel_visible_ok", False))
    handoff_ok = bool(rep.get("bimanual_handoff_ok", True))

    if rep.get("final_phase") != "done":
        label, reason = "incomplete", f"final_phase={rep.get('final_phase')}"
    elif ik_total > 0:
        label, reason = "ik_fail", f"ik_failures={ik_total}"
    elif not handoff_ok:
        label, reason = "dropped_before_handoff", f"handoff_min_z={rep.get('handoff_min_z_m')}"
    elif lbl_ang >= max_angle_deg:
        label, reason = "label_not_up", f"label_angle={lbl_ang:.2f}deg"
    elif not proj_ok:
        label, reason = "label_not_visible_main", f"fin_proj={fin_proj}"
    elif not on_belt:
        label, reason = "off_belt", f"detail={rep.get('final_on_belt_detail')}"
    elif not stably_riding:
        label, reason = "unstable", f"rel_vel={rep.get('final_on_belt_detail', {}).get('rel_vel_m_s')}"
    elif dec == "ALREADY_UP" and max_vel > 0.25:
        label, reason = "spurious_move", f"already_up max_vel={max_vel:.2f}"
    elif dur_s is not None and dur_s > max_duration_s:
        label, reason = "slow", f"dur={dur_s:.2f}s"
    else:
        label, reason = "clean", "ok"

    if dec == "ALREADY_UP":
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
        "pouch_id": rep.get("pouch_id"),
        "asset_split": rep.get("asset_split", "seen"),
        "face_init": rep.get("face_init"),
        "stage1_decision": dec,
        "t_trigger_s": rep.get("t_trigger_s"),
        "t_place_done_s": rep.get("t_place_done_s"),
        "flip_duration_s": dur_s,
        "final_label_up_angle_deg": lbl_ang,
        "max_rms_deform_mm": rep.get("max_rms_deform_mm"),
        "final_rms_deform_mm": rep.get("final_rms_deform_mm"),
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
    ap.add_argument("batch_dirs", type=Path, nargs="+")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-angle-deg", type=float, default=6.0)
    ap.add_argument("--max-duration-s", type=float, default=9.0)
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
    dec_counts: dict[str, int] = {}
    for r in records:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
        if r["label"] == "clean":
            k = str(r.get("stage1_decision") or "unknown")
            dec_counts[k] = dec_counts.get(k, 0) + 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tsv_lines = ["episode\tlabel\tseed\tpouch_id\tsplit\tface\tdecision\tdur_s\tang_deg\tdef_max_mm\ttrain_frames\treason"]
    for r in records:
        tsv_lines.append(
            f"{r.get('episode_name', Path(r['run']).name)}\t{r['label']}\t{r.get('seed','')}\t{r.get('pouch_id','')}\t"
            f"{r.get('asset_split','')}\t{r.get('face_init','')}\t{r.get('stage1_decision','')}\t"
            f"{r.get('flip_duration_s','')}\t{r.get('final_label_up_angle_deg','')}\t{r.get('max_rms_deform_mm','')}\t"
            f"{r.get('training_frames','')}\t{r['reason']}"
        )
    (args.out_dir / "labels.tsv").write_text("\n".join(tsv_lines) + "\n")

    clean_eps = [r for r in records if r["label"] == "clean"]
    manifest = {
        "schema_version": 1,
        "task": "ur3_conveyor_soft_parcel",
        "total_scanned": len(records),
        "label_counts": counts,
        "clean_count": len(clean_eps),
        "clean_decision_counts": dec_counts,
        "episodes": clean_eps,
    }
    (args.out_dir / "clean_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Audited {len(records)} episodes -> {counts} (clean: {len(clean_eps)}/{len(records)})")
    print(f"Clean decisions: {dec_counts}")


if __name__ == "__main__":
    main()
