"""Assemble Visual Jev structured annotations & lossless PNG keyframes for 2-sided soft pouches.

Labels:
  - `entry` (t_trigger):
      object_type="SOFT_PARCEL", stage1_decision="ALREADY_UP" | "FACE_DOWN_FLIP", subgoal_prompt
    + P0 `EMPTY` belt samples (`empty_belt/`): object_type="EMPTY", stage1_decision="EMPTY_BELT"
  - `verify`:
      pos: t_place_done_s + 0.30s (and ALREADY_UP frame) -> is_done=True, label_tilt_deg
      neg: non-up entry frames + mid-flip pre-release frames -> is_done=False, label_tilt_deg
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from soft_parcel_expert import SUBGOAL_PROMPTS  # noqa: E402


def copy_cam_triple(src_info: dict, dst_dir: Path, prefix: str) -> dict[str, str]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for cam in ("main", "wrist_left", "wrist_right"):
        src = Path(src_info[cam])
        if not src.is_file():
            raise FileNotFoundError(f"Missing Jev keyframe {src}")
        dst = dst_dir / f"{prefix}_{cam}.png"
        shutil.copy2(src, dst)
        out[cam] = str(dst.relative_to(dst_dir.parent.parent))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "jev_dataset")
    ap.add_argument("--empty-belt-jsonl", type=Path, default=None)
    ap.add_argument("--include-unseen", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    episodes = manifest["episodes"]
    if not args.include_unseen:
        episodes = [e for e in episodes if e.get("asset_split") == "seen"]

    out_dir = args.out_dir.resolve()
    frames_root = out_dir / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    annotations: list[dict] = []
    counts: dict[str, int] = {}

    def add_ann(rec: dict, key: str) -> None:
        annotations.append(rec)
        counts[key] = counts.get(key, 0) + 1

    for ep in episodes:
        ep_name = ep["episode_name"]
        jf = ep.get("jev_frames") or {}
        dec = ep["stage1_decision"]
        seed = ep.get("seed")
        pid = ep["pouch_id"]

        if "entry" in jf:
            ep_out = frames_root / ep_name
            imgs = copy_cam_triple(jf["entry"], ep_out, "entry")
            add_ann({
                "sample_id": f"{ep_name}__entry",
                "episode": ep_name,
                "seed": seed,
                "pouch_id": pid,
                "asset_split": ep["asset_split"],
                "phase": "entry",
                "object_type": "SOFT_PARCEL",
                "stage1_decision": dec,
                "subgoal_prompt": SUBGOAL_PROMPTS.get(dec, ep["instruction"]),
                "t_s": jf["entry"].get("t_s"),
                "label_tilt_deg": jf["entry"].get("label_tilt_deg"),
                "images": imgs,
            }, f"entry:{dec}")

            if dec != "ALREADY_UP":
                add_ann({
                    "sample_id": f"{ep_name}__verify_neg_entry",
                    "episode": ep_name,
                    "seed": seed,
                    "pouch_id": pid,
                    "asset_split": ep["asset_split"],
                    "phase": "verify",
                    "object_type": "SOFT_PARCEL",
                    "is_done": False,
                    "neg_source": "entry_not_up",
                    "label_tilt_deg": jf["entry"].get("label_tilt_deg"),
                    "t_s": jf["entry"].get("t_s"),
                    "images": imgs,
                }, "verify:neg_entry")

        if "verify_pos" in jf:
            ep_out = frames_root / ep_name
            imgs = copy_cam_triple(jf["verify_pos"], ep_out, "verify_pos")
            add_ann({
                "sample_id": f"{ep_name}__verify_pos",
                "episode": ep_name,
                "seed": seed,
                "pouch_id": pid,
                "asset_split": ep["asset_split"],
                "phase": "verify",
                "object_type": "SOFT_PARCEL",
                "is_done": True,
                "pos_source": "already_up" if dec == "ALREADY_UP" else "post_place_0p3s",
                "label_tilt_deg": jf["verify_pos"].get("label_tilt_deg", ep.get("final_label_up_angle_deg")),
                "t_s": jf["verify_pos"].get("t_s"),
                "images": imgs,
            }, "verify:pos")

        if "mid_neg" in jf and dec != "ALREADY_UP":
            ep_out = frames_root / ep_name
            imgs = copy_cam_triple(jf["mid_neg"], ep_out, "mid_neg")
            add_ann({
                "sample_id": f"{ep_name}__verify_neg_mid",
                "episode": ep_name,
                "seed": seed,
                "pouch_id": pid,
                "asset_split": ep["asset_split"],
                "phase": "verify",
                "object_type": "SOFT_PARCEL",
                "is_done": False,
                "neg_source": "mid_flip",
                "label_tilt_deg": jf["mid_neg"].get("label_tilt_deg"),
                "t_s": jf["mid_neg"].get("t_s"),
                "images": imgs,
            }, "verify:neg_mid")

    if args.empty_belt_jsonl is not None and args.empty_belt_jsonl.is_file():
        for line in args.empty_belt_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rel_imgs = {}
            for ck, p_str in r["images"].items():
                p = Path(p_str)
                # Ensure path resolves cleanly inside out_dir/empty_belt/
                rel_imgs[ck] = f"empty_belt/{p.name}"
            r["images"] = rel_imgs
            add_ann(r, f"entry:EMPTY_{r.get('home_mode', 'default')}")

    ann_path = out_dir / "jev_annotations.jsonl"
    ann_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in annotations) + "\n")
    stats = {"total_annotations": len(annotations), "source_episodes": len(episodes), "counts": counts}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    print(f"Built Soft-Parcel Visual Jev dataset -> {ann_path}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
