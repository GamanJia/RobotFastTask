"""Assemble structured `jev_dataset/` keyframes and `jev_annotations.jsonl` for Visual Jev training.

Aggregates raw lossless PNG keyframes (`main.png`, `wrist_left.png`, `wrist_right.png`) from
all clean training episodes (PLUS optional P0 `empty_belt` frames) into a clean, self-contained
directory with exact structured labels:
  1. `entry`  (t_trigger frame): object_type="PARCEL", stage1_decision, subgoal_prompt
  2. `reveal` (t_reveal frame, OCCLUDED episodes only): prev_action="OCCLUDED_REVEAL", stage2_decision, subgoal_prompt
  3. `verify` (pos): t_place_done_s + 0.3s (and ALREADY_UP frame) -> is_done=True, qr_tilt_deg
  4. `verify` (neg): non-up entry frame + mid-flip pre-release frame -> is_done=False, qr_tilt_deg
  5. `empty`  (optional P0 empty_belt): phase="entry", object_type="EMPTY", stage1_decision="EMPTY_BELT"
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from box_flip_expert import SUBGOAL_PROMPTS  # noqa: E402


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
    ap.add_argument("--manifest", type=Path, required=True, help="clean_manifest.json from label_and_filter.py")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "jev_dataset")
    ap.add_argument("--empty-belt-jsonl", type=Path, default=None, help="Optional P0 empty_belt_annotations.jsonl")
    ap.add_argument("--include-unseen", action="store_true", help="Default False: strictly exclude unseen from train Jev")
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
        ep_dir = Path(ep["run"])
        jf = ep.get("jev_frames") or {}
        s1_cls = ep["stage1_class"]
        s1_dec = ep["stage1_decision"]
        s2_dec = ep.get("stage2_decision")
        seed = ep.get("seed")
        box_id = ep["box_id"]

        # 1. entry sample (t_trigger)
        if "entry" in jf:
            ep_out = frames_root / ep_name
            imgs = copy_cam_triple(jf["entry"], ep_out, "entry")
            add_ann({
                "sample_id": f"{ep_name}__entry",
                "episode": ep_name,
                "seed": seed,
                "box_id": box_id,
                "asset_split": ep["asset_split"],
                "phase": "entry",
                "object_type": "PARCEL",
                "stage1_decision": s1_dec,
                "subgoal_prompt": SUBGOAL_PROMPTS.get(s1_dec, ep["instruction"]),
                "t_s": jf["entry"].get("t_s"),
                "qr_tilt_deg": jf["entry"].get("qr_tilt_deg"),
                "images": imgs,
            }, f"entry:{s1_dec}")

            # 4a. verify negative sample from non-up entry frame!
            if s1_cls != "ALREADY_UP":
                add_ann({
                    "sample_id": f"{ep_name}__verify_neg_entry",
                    "episode": ep_name,
                    "seed": seed,
                    "box_id": box_id,
                    "asset_split": ep["asset_split"],
                    "phase": "verify",
                    "object_type": "PARCEL",
                    "is_done": False,
                    "neg_source": "entry_not_up",
                    "qr_tilt_deg": jf["entry"].get("qr_tilt_deg"),
                    "t_s": jf["entry"].get("t_s"),
                    "images": imgs,
                }, "verify:neg_entry")

        # 2. reveal sample (OCCLUDED episodes ONLY, at t_reveal stable hold)
        if s1_cls == "OCCLUDED" and "reveal" in jf and s2_dec:
            ep_out = frames_root / ep_name
            imgs = copy_cam_triple(jf["reveal"], ep_out, "reveal")
            add_ann({
                "sample_id": f"{ep_name}__reveal",
                "episode": ep_name,
                "seed": seed,
                "box_id": box_id,
                "asset_split": ep["asset_split"],
                "phase": "reveal",
                "object_type": "PARCEL",
                "prev_action": "OCCLUDED_REVEAL",
                "stage2_decision": s2_dec,
                "subgoal_prompt": SUBGOAL_PROMPTS.get(s2_dec, ep["instruction"]),
                "t_s": jf["reveal"].get("t_s"),
                "qr_tilt_deg": jf["reveal"].get("qr_tilt_deg"),
                "images": imgs,
            }, f"reveal:{s2_dec}")

        # 3. verify positive sample (t_place_done_s + 0.3s or ALREADY_UP)
        if "verify_pos" in jf:
            ep_out = frames_root / ep_name
            imgs = copy_cam_triple(jf["verify_pos"], ep_out, "verify_pos")
            add_ann({
                "sample_id": f"{ep_name}__verify_pos",
                "episode": ep_name,
                "seed": seed,
                "box_id": box_id,
                "asset_split": ep["asset_split"],
                "phase": "verify",
                "object_type": "PARCEL",
                "is_done": True,
                "pos_source": "already_up" if s1_cls == "ALREADY_UP" else "post_place_0p3s",
                "qr_tilt_deg": jf["verify_pos"].get("qr_tilt_deg", ep.get("final_qr_up_angle_deg")),
                "t_s": jf["verify_pos"].get("t_s"),
                "images": imgs,
            }, "verify:pos")

        # 4b. verify negative sample mid-flip before placement!
        if "mid_neg" in jf and s1_cls != "ALREADY_UP":
            ep_out = frames_root / ep_name
            imgs = copy_cam_triple(jf["mid_neg"], ep_out, "mid_neg")
            add_ann({
                "sample_id": f"{ep_name}__verify_neg_mid",
                "episode": ep_name,
                "seed": seed,
                "box_id": box_id,
                "asset_split": ep["asset_split"],
                "phase": "verify",
                "object_type": "PARCEL",
                "is_done": False,
                "neg_source": "mid_flip",
                "qr_tilt_deg": jf["mid_neg"].get("qr_tilt_deg"),
                "t_s": jf["mid_neg"].get("t_s"),
                "images": imgs,
            }, "verify:neg_mid")

    # 5. Optional P0 empty_belt samples (object_type="EMPTY")
    if args.empty_belt_jsonl is not None and args.empty_belt_jsonl.is_file():
        for line in args.empty_belt_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            # Relativize paths if inside out_dir
            rel_imgs = {}
            for ck, p_str in r["images"].items():
                p = Path(p_str)
                try:
                    rel_imgs[ck] = str(p.relative_to(out_dir))
                except ValueError:
                    rel_imgs[ck] = str(p)
            r["images"] = rel_imgs
            add_ann(r, f"entry:EMPTY_{r.get('home_mode', 'default')}")

    ann_path = out_dir / "jev_annotations.jsonl"
    ann_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in annotations) + "\n")
    stats = {
        "total_annotations": len(annotations),
        "source_episodes": len(episodes),
        "counts": counts,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    print(f"Built Visual Jev dataset -> {ann_path}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
