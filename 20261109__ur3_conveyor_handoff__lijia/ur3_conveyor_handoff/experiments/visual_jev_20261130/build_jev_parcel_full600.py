#!/usr/bin/env python3
"""Build Full-600 Parcel + 80 Empty-Belt Visual Jev JSONL manifests from Data Generation AI's
official `ur3_conveyor_box_flip/jev_dataset/jev_annotations.jsonl` (2,600 rows) + held-out
`dev_seen_20` validation split.

Strict anti-leakage guards:
  - Asserts ZERO seed overlap between train600, dev_seen_20, and blind_unseen_16.
  - Asserts ZERO unseen box_ids in train or val.
  - Asserts ZERO missing image paths on disk.
  - Deduplicates `verify:neg_entry` (which points to the same `entry_main.png` already
    annotated with `Q3_parcel_qr_up="NO"` via `entry`), while retaining ALL 600 `entry`,
    300 `reveal`, 510 `verify:neg_mid`, and 600 `verify:pos` keyframes (2,010 unique Parcel
    train keyframes + 67 `dev_seen_20` val keyframes + 80 Empty keyframes).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time


JEV_ROI_XYXY = [0, 112, 640, 432]
VALID_ST1 = ("ALREADY_UP", "VISIBLE_SIDE_FRONT", "VISIBLE_SIDE_LEFT", "VISIBLE_SIDE_RIGHT", "OCCLUDED_REVEAL")
VALID_ST2 = ("HANDOFF_FLIP_FROM_FRONT", "HANDOFF_ALREADY_UP", "HANDOFF_FLIP_FROM_BOTTOM")


def parse_episode_dir(ep_dir: Path, split_override: str) -> list[dict]:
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

    records = []
    entry_png = jf / "entry_main.png"
    if entry_png.is_file() and st1 in VALID_ST1:
        records.append({
            "id": f"parcel_{ep_dir.name}_entry",
            "source_pool": f"parcel:{ep_dir.parent.name}",
            "frame_kind": "parcel_entry",
            "source_image_path": str(entry_png.resolve()),
            "seed": seed,
            "box_id": box_id,
            "box_split": box_split,
            "split": split_override,
            "jev_labels": {
                "Q1_route": "PARCEL",
                "Q2_parcel_stage1": st1,
                "Q3_parcel_qr_up": "YES" if st1 == "ALREADY_UP" else "NO",
            },
            "jev_roi_xyxy": JEV_ROI_XYXY,
        })

    reveal_png = jf / "reveal_main.png"
    if reveal_png.is_file() and st2 in VALID_ST2:
        records.append({
            "id": f"parcel_{ep_dir.name}_reveal",
            "source_pool": f"parcel:{ep_dir.parent.name}",
            "frame_kind": "parcel_reveal",
            "source_image_path": str(reveal_png.resolve()),
            "seed": seed,
            "box_id": box_id,
            "box_split": box_split,
            "split": split_override,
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
            "split": split_override,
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
            "split": split_override,
            "jev_labels": {
                "Q1_route": "PARCEL",
                "Q3_parcel_qr_up": "YES",
            },
            "jev_roi_xyxy": JEV_ROI_XYXY,
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jev-dataset-dir",
        type=Path,
        default=Path("/data1/zw/robotics/llj/ur3_conveyor_box_flip/jev_dataset"),
    )
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=Path("/data1/zw/robotics/llj/ur3_conveyor_box_flip/runs/dataset_v2/dev_seen_20"),
    )
    parser.add_argument(
        "--blind-dir",
        type=Path,
        default=Path("/data1/zw/robotics/llj/ur3_conveyor_box_flip/runs/dataset_v2/blind_unseen_16"),
    )
    parser.add_argument("--out-parcel-jsonl", required=True, type=Path)
    parser.add_argument("--out-empty-jsonl", required=True, type=Path)
    args = parser.parse_args()

    ann_path = args.jev_dataset_dir / "jev_annotations.jsonl"
    assert ann_path.is_file(), f"Missing {ann_path}"

    # Collect blind_unseen_16 seeds to guarantee ZERO leakage
    blind_seeds = set()
    blind_boxes = set()
    if args.blind_dir.is_dir():
        for rp in sorted(args.blind_dir.glob("*/report.json")):
            rep = json.loads(rp.read_text(encoding="utf-8"))
            blind_seeds.add(int(rep["seed"]))
            blind_boxes.add(str(rep.get("box_id", "")))

    parcel_train: list[dict] = []
    empty_by_mode: dict[str, list[dict]] = {"clothes_home_0p07m": [], "parcel_home_0p14m": []}
    missing_imgs = 0
    skipped_dup_verify_neg_entry = 0
    train_seeds: set[int] = set()

    with ann_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            img_rel = r["images"]["main"]
            img_abs = (args.jev_dataset_dir / img_rel).resolve()
            if not img_abs.is_file():
                missing_imgs += 1
                continue

            obj = str(r.get("object_type", ""))
            phase = str(r.get("phase", ""))

            if obj == "EMPTY":
                mode = str(r.get("home_mode", "unknown"))
                empty_by_mode.setdefault(mode, []).append({
                    "id": str(r["sample_id"]),
                    "source_pool": f"empty:{mode}",
                    "frame_kind": "empty_belt",
                    "source_image_path": str(img_abs),
                    "home_mode": mode,
                    "split": "train",
                    "jev_labels": {"Q1_route": "EMPTY"},
                    "jev_roi_xyxy": JEV_ROI_XYXY,
                })
                continue

            assert obj == "PARCEL", f"Unexpected object_type: {obj}"
            assert str(r.get("asset_split", "seen")) == "seen", f"Non-seen asset in train: {r}"
            seed = int(r["seed"])
            box_id = str(r["box_id"])
            assert seed not in blind_seeds, f"LEAKAGE: train seed {seed} in blind_unseen_16!"
            assert box_id not in blind_boxes, f"LEAKAGE: train box_id {box_id} in blind_unseen_16!"
            train_seeds.add(seed)

            if phase == "entry":
                st1 = str(r["stage1_decision"])
                assert st1 in VALID_ST1, f"Unknown stage1_decision: {st1}"
                parcel_train.append({
                    "id": str(r["sample_id"]),
                    "source_pool": "parcel:final_train_600",
                    "frame_kind": "parcel_entry",
                    "source_image_path": str(img_abs),
                    "seed": seed,
                    "box_id": box_id,
                    "box_split": "seen",
                    "split": "train",
                    "jev_labels": {
                        "Q1_route": "PARCEL",
                        "Q2_parcel_stage1": st1,
                        "Q3_parcel_qr_up": "YES" if st1 == "ALREADY_UP" else "NO",
                    },
                    "jev_roi_xyxy": JEV_ROI_XYXY,
                })
            elif phase == "reveal":
                st2 = str(r["stage2_decision"])
                assert st2 in VALID_ST2, f"Unknown stage2_decision: {st2}"
                parcel_train.append({
                    "id": str(r["sample_id"]),
                    "source_pool": "parcel:final_train_600",
                    "frame_kind": "parcel_reveal",
                    "source_image_path": str(img_abs),
                    "seed": seed,
                    "box_id": box_id,
                    "box_split": "seen",
                    "split": "train",
                    "jev_labels": {
                        "Q1_route": "PARCEL",
                        "Q2_parcel_stage2": st2,
                        "Q3_parcel_qr_up": "YES" if st2 == "HANDOFF_ALREADY_UP" else "NO",
                    },
                    "jev_roi_xyxy": JEV_ROI_XYXY,
                })
            elif phase == "verify":
                if r.get("neg_source") == "entry_not_up":
                    # Same entry_main.png already carries Q3_parcel_qr_up="NO" from phase=="entry"
                    skipped_dup_verify_neg_entry += 1
                    continue
                is_done = bool(r["is_done"])
                parcel_train.append({
                    "id": str(r["sample_id"]),
                    "source_pool": "parcel:final_train_600",
                    "frame_kind": "parcel_verify_pos" if is_done else "parcel_mid_neg",
                    "source_image_path": str(img_abs),
                    "seed": seed,
                    "box_id": box_id,
                    "box_split": "seen",
                    "split": "train",
                    "jev_labels": {
                        "Q1_route": "PARCEL",
                        "Q3_parcel_qr_up": "YES" if is_done else "NO",
                    },
                    "jev_roi_xyxy": JEV_ROI_XYXY,
                })
            else:
                raise ValueError(f"Unknown phase: {phase}")

    assert missing_imgs == 0, f"Found {missing_imgs} missing images!"

    # Stratified 80/20 split for empty_belt (32/8 per home_mode = 64 train / 16 val)
    empty_records: list[dict] = []
    for mode, items in sorted(empty_by_mode.items()):
        items = sorted(items, key=lambda x: x["id"])
        n_val = max(1, int(round(0.20 * len(items))))
        for idx, rec in enumerate(items):
            rec["split"] = "val" if idx >= len(items) - n_val else "train"
            empty_records.append(rec)

    # Parse held-out dev_seen_20 as Parcel val
    parcel_val: list[dict] = []
    val_seeds: set[int] = set()
    for ep in sorted(args.val_dir.iterdir()):
        if ep.is_dir():
            recs = parse_episode_dir(ep, split_override="val")
            for rec in recs:
                assert rec["box_split"] == "seen", f"Non-seen box in val: {rec}"
                assert rec["seed"] not in train_seeds, f"LEAKAGE: val seed {rec['seed']} in train600!"
                assert rec["seed"] not in blind_seeds, f"LEAKAGE: val seed {rec['seed']} in blind_unseen_16!"
                val_seeds.add(rec["seed"])
                parcel_val.append(rec)

    parcel_all = parcel_train + parcel_val
    args.out_parcel_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_parcel_jsonl.open("w", encoding="utf-8") as f:
        for rec in parcel_all:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    args.out_empty_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_empty_jsonl.open("w", encoding="utf-8") as f:
        for rec in empty_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_annotations": str(ann_path),
        "val_dir": str(args.val_dir),
        "anti_leakage": {
            "train_unique_seeds": len(train_seeds),
            "val_unique_seeds": len(val_seeds),
            "blind_unique_seeds": len(blind_seeds),
            "train_val_overlap": len(train_seeds & val_seeds),
            "train_blind_overlap": len(train_seeds & blind_seeds),
            "val_blind_overlap": len(val_seeds & blind_seeds),
            "missing_images": missing_imgs,
        },
        "skipped_dup_verify_neg_entry": skipped_dup_verify_neg_entry,
        "parcel": {
            "total_keyframes": len(parcel_all),
            "by_split": dict(Counter(r["split"] for r in parcel_all)),
            "by_frame_kind_train": dict(Counter(r["frame_kind"] for r in parcel_train)),
            "by_frame_kind_val": dict(Counter(r["frame_kind"] for r in parcel_val)),
            "by_stage1_train": dict(Counter(r["jev_labels"].get("Q2_parcel_stage1") for r in parcel_train if "Q2_parcel_stage1" in r["jev_labels"])),
            "by_stage2_train": dict(Counter(r["jev_labels"].get("Q2_parcel_stage2") for r in parcel_train if "Q2_parcel_stage2" in r["jev_labels"])),
            "by_qr_up_train": dict(Counter(r["jev_labels"].get("Q3_parcel_qr_up") for r in parcel_train if "Q3_parcel_qr_up" in r["jev_labels"])),
            "by_stage1_val": dict(Counter(r["jev_labels"].get("Q2_parcel_stage1") for r in parcel_val if "Q2_parcel_stage1" in r["jev_labels"])),
            "by_stage2_val": dict(Counter(r["jev_labels"].get("Q2_parcel_stage2") for r in parcel_val if "Q2_parcel_stage2" in r["jev_labels"])),
            "by_qr_up_val": dict(Counter(r["jev_labels"].get("Q3_parcel_qr_up") for r in parcel_val if "Q3_parcel_qr_up" in r["jev_labels"])),
        },
        "empty_belt": {
            "total_keyframes": len(empty_records),
            "by_split": dict(Counter(r["split"] for r in empty_records)),
            "by_home_mode_split": dict(Counter(f"{r['home_mode']}:{r['split']}" for r in empty_records)),
        },
    }
    args.out_parcel_jsonl.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
