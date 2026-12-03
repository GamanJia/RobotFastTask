#!/usr/bin/env python3
"""Convert Data Generation AI's `ur3_conveyor_box_flip/runs/dataset_v2/` episodes into
`jev_parcel_annotations.jsonl` for Joint Dual-Task `Visual Jev-0.8B / 2B` Answer-SFT.

Strictly excludes `blind_unseen_16` from training/val! Uses `train_600` (split 90/10 by seed)
or any supplied clean manifest / directory containing `report.json` + `jev_frames/*.png`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time


JEV_ROI_XYXY = [0, 112, 640, 432]


def parse_episode_dir(ep_dir: Path, split_override: str | None = None) -> list[dict]:
    rep_p = ep_dir / "report.json"
    jf = ep_dir / "jev_frames"
    if not (rep_p.is_file() and jf.is_dir()):
        return []
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    if not rep.get("success", False):
        return []
    seed = int(rep.get("seed", 0))
    box_id = str(rep.get("box_id", "unknown"))
    box_split = str(rep.get("box_split", "seen"))
    st1 = rep.get("stage1_decision") or rep.get("stage1_class")
    st2 = rep.get("stage2_decision")

    # Map stage1/stage2 to locked Visual Jev options (all 5 Stage-1 + all 3 Stage-2 classes)
    valid_st1 = ("ALREADY_UP", "VISIBLE_SIDE_FRONT", "VISIBLE_SIDE_LEFT", "VISIBLE_SIDE_RIGHT", "OCCLUDED_REVEAL")
    records = []
    entry_png = jf / "entry_main.png"
    if entry_png.is_file() and st1 in valid_st1:
        records.append({
            "id": f"parcel_{ep_dir.name}_entry",
            "source_pool": f"parcel:{ep_dir.parent.name}",
            "frame_kind": "parcel_entry",
            "source_image_path": str(entry_png.resolve()),
            "seed": seed,
            "box_id": box_id,
            "box_split": box_split,
            "split": split_override or "train",
            "jev_labels": {
                "Q1_route": "PARCEL",
                "Q2_parcel_stage1": st1,
                "Q3_parcel_qr_up": "YES" if st1 == "ALREADY_UP" else "NO",
            },
            "jev_roi_xyxy": JEV_ROI_XYXY,
        })

    reveal_png = jf / "reveal_main.png"
    if reveal_png.is_file() and st2 in ("HANDOFF_FLIP_FROM_FRONT", "HANDOFF_ALREADY_UP", "HANDOFF_FLIP_FROM_BOTTOM"):
        records.append({
            "id": f"parcel_{ep_dir.name}_reveal",
            "source_pool": f"parcel:{ep_dir.parent.name}",
            "frame_kind": "parcel_reveal",
            "source_image_path": str(reveal_png.resolve()),
            "seed": seed,
            "box_id": box_id,
            "box_split": box_split,
            "split": split_override or "train",
            "jev_labels": {
                "Q1_route": "PARCEL",
                "Q2_parcel_stage2": st2,
                "Q3_parcel_qr_up": "YES" if st2 == "HANDOFF_ALREADY_UP" else "NO",
            },
            "jev_roi_xyxy": JEV_ROI_XYXY,
        })

    mid_neg_png = jf / "mid_neg_main.png"
    if mid_neg_png.is_file():
        records.append({
            "id": f"parcel_{ep_dir.name}_mid_neg",
            "source_pool": f"parcel:{ep_dir.parent.name}",
            "frame_kind": "parcel_mid_neg",
            "source_image_path": str(mid_neg_png.resolve()),
            "seed": seed,
            "box_id": box_id,
            "box_split": box_split,
            "split": split_override or "train",
            "jev_labels": {
                "Q1_route": "PARCEL",
                "Q3_parcel_qr_up": "NO",
            },
            "jev_roi_xyxy": JEV_ROI_XYXY,
        })

    verify_pos_png = jf / "verify_pos_main.png"
    if verify_pos_png.is_file():
        records.append({
            "id": f"parcel_{ep_dir.name}_verify_pos",
            "source_pool": f"parcel:{ep_dir.parent.name}",
            "frame_kind": "parcel_verify_pos",
            "source_image_path": str(verify_pos_png.resolve()),
            "seed": seed,
            "box_id": box_id,
            "box_split": box_split,
            "split": split_override or "train",
            "jev_labels": {
                "Q1_route": "PARCEL",
                "Q3_parcel_qr_up": "YES",
            },
            "jev_roi_xyxy": JEV_ROI_XYXY,
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", required=True, type=Path)
    parser.add_argument("--val-dir", type=Path, default=None, help="Optional held-out seen val dir (e.g. dev_seen_20); NEVER pass blind_unseen_16!")
    parser.add_argument("--out-jsonl", required=True, type=Path)
    args = parser.parse_args()

    assert "blind" not in str(args.train_dir).lower(), "Refusing to ingest blind dir into training!"
    if args.val_dir is not None:
        assert "blind" not in str(args.val_dir).lower(), "Refusing to ingest blind dir into val!"

    records = []
    for ep in sorted(args.train_dir.iterdir()):
        if ep.is_dir():
            recs = parse_episode_dir(ep, split_override=None)
            # Only seen boxes in train
            records.extend([r for r in recs if r["box_split"] == "seen"])

    if args.val_dir is not None and args.val_dir.is_dir():
        for ep in sorted(args.val_dir.iterdir()):
            if ep.is_dir():
                records.extend(parse_episode_dir(ep, split_override="val"))
    else:
        # 90/10 split by seed
        seeds = sorted({r["seed"] for r in records})
        rng = random.Random(20261130)
        rng.shuffle(seeds)
        val_seeds = set(seeds[: max(1, int(round(0.10 * len(seeds))))])
        for r in records:
            r["split"] = "val" if r["seed"] in val_seeds else "train"

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_keyframes": len(records),
        "by_split": dict(Counter(r["split"] for r in records)),
        "by_frame_kind": dict(Counter(r["frame_kind"] for r in records)),
        "by_stage1": dict(Counter(r["jev_labels"].get("Q2_parcel_stage1") for r in records if "Q2_parcel_stage1" in r["jev_labels"])),
        "by_stage2": dict(Counter(r["jev_labels"].get("Q2_parcel_stage2") for r in records if "Q2_parcel_stage2" in r["jev_labels"])),
        "by_qr_up": dict(Counter(r["jev_labels"].get("Q3_parcel_qr_up") for r in records if "Q3_parcel_qr_up" in r["jev_labels"])),
    }
    args.out_jsonl.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
