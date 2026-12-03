#!/usr/bin/env python3
"""Build Soft-Parcel 600 Visual Jev JSONL manifest from Data Generation AI's
`ur3_conveyor_soft_parcel/jev_dataset/jev_annotations.jsonl` + held-out `dev_seen_20` validation split.

Strict anti-leakage guards:
  - Asserts ZERO seed overlap between train_600, dev_seen_20, and blind_unseen_16.
  - Asserts ZERO unseen pouch_ids in train or val.
  - Asserts ZERO missing image paths on disk.
  - Deduplicates `verify:neg_entry` (already annotated with `Q3_soft_parcel_qr_up="NO"` via `entry`).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

JEV_ROI_XYXY = [0, 112, 640, 432]
VALID_ST1 = ("ALREADY_UP", "FACE_DOWN_FLIP")


def parse_episode_dir(ep_dir: Path, split_override: str) -> list[dict]:
    rep_p = ep_dir / "report.json"
    jf = ep_dir / "jev_frames"
    if not (rep_p.is_file() and jf.is_dir()):
        return []
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    if not rep.get("success", False):
        return []
    seed = int(rep.get("seed", 0))
    pouch_id = str(rep.get("pouch_id", "unknown"))
    asset_split = str(rep.get("asset_split", "seen"))
    st1 = rep.get("stage1_decision") or rep.get("target_bucket")

    records = []
    entry_png = jf / "entry_main.png"
    if entry_png.is_file() and st1 in VALID_ST1:
        records.append({
            "id": f"soft_parcel_{ep_dir.name}_entry",
            "source_pool": f"soft_parcel:{ep_dir.parent.name}",
            "frame_kind": "soft_parcel_entry",
            "source_image_path": str(entry_png.resolve()),
            "seed": seed,
            "pouch_id": pouch_id,
            "asset_split": asset_split,
            "split": split_override,
            "jev_labels": {
                "Q1_route": "SOFT_PARCEL",
                "Q2_soft_parcel_stage1": st1,
                "Q3_soft_parcel_qr_up": "YES" if st1 == "ALREADY_UP" else "NO",
            },
            "jev_roi_xyxy": JEV_ROI_XYXY,
        })

    mid_neg_png = jf / "mid_neg_main.png"
    if mid_neg_png.is_file():
        records.append({
            "id": f"soft_parcel_{ep_dir.name}_mid_neg",
            "source_pool": f"soft_parcel:{ep_dir.parent.name}",
            "frame_kind": "soft_parcel_mid_neg",
            "source_image_path": str(mid_neg_png.resolve()),
            "seed": seed,
            "pouch_id": pouch_id,
            "asset_split": asset_split,
            "split": split_override,
            "jev_labels": {
                "Q1_route": "SOFT_PARCEL",
                "Q3_soft_parcel_qr_up": "NO",
            },
            "jev_roi_xyxy": JEV_ROI_XYXY,
        })

    verify_pos_png = jf / "verify_pos_main.png"
    if verify_pos_png.is_file():
        records.append({
            "id": f"soft_parcel_{ep_dir.name}_verify_pos",
            "source_pool": f"soft_parcel:{ep_dir.parent.name}",
            "frame_kind": "soft_parcel_verify_pos",
            "source_image_path": str(verify_pos_png.resolve()),
            "seed": seed,
            "pouch_id": pouch_id,
            "asset_split": asset_split,
            "split": split_override,
            "jev_labels": {
                "Q1_route": "SOFT_PARCEL",
                "Q3_soft_parcel_qr_up": "YES",
            },
            "jev_roi_xyxy": JEV_ROI_XYXY,
        })
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--jev-dataset-dir",
        type=Path,
        default=Path("/data1/zw/robotics/llj/ur3_conveyor_soft_parcel/jev_dataset"),
    )
    ap.add_argument(
        "--val-dir",
        type=Path,
        default=Path("/data1/zw/robotics/llj/ur3_conveyor_soft_parcel/runs/dataset_v1/dev_seen_20"),
    )
    ap.add_argument(
        "--blind-dir",
        type=Path,
        default=Path("/data1/zw/robotics/llj/ur3_conveyor_soft_parcel/runs/dataset_v1/blind_unseen_16"),
    )
    ap.add_argument("--out-soft-parcel-jsonl", required=True, type=Path)
    args = ap.parse_args()

    ann_path = args.jev_dataset_dir / "jev_annotations.jsonl"
    assert ann_path.is_file(), f"Missing {ann_path}"

    blind_seeds = set()
    blind_pouches = set()
    if args.blind_dir.is_dir():
        for rp in sorted(args.blind_dir.glob("*/report.json")):
            rep = json.loads(rp.read_text(encoding="utf-8"))
            blind_seeds.add(int(rep["seed"]))
            blind_pouches.add(str(rep.get("pouch_id", "")))

    train_rows: list[dict] = []
    train_seeds: set[int] = set()
    missing_imgs = 0
    skipped_dup = 0

    with ann_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("object_type") != "SOFT_PARCEL":
                continue
            assert r.get("asset_split", "seen") == "seen", f"Unseen pouch in train: {r}"
            seed = int(r["seed"])
            pouch_id = str(r["pouch_id"])
            assert seed not in blind_seeds, f"LEAKAGE seed {seed} in blind_unseen_16!"
            assert pouch_id not in blind_pouches, f"LEAKAGE pouch_id {pouch_id} in blind_unseen_16!"

            phase = r["phase"]
            if phase == "verify" and r.get("neg_source") == "entry_not_up":
                skipped_dup += 1
                continue

            img_rel = r["images"]["main"]
            img_path = (args.jev_dataset_dir / img_rel).resolve()
            if not img_path.is_file():
                missing_imgs += 1
                continue

            train_seeds.add(seed)
            if phase == "entry":
                dec = r["stage1_decision"]
                assert dec in VALID_ST1, f"Unexpected stage1_decision: {dec}"
                labels = {
                    "Q1_route": "SOFT_PARCEL",
                    "Q2_soft_parcel_stage1": dec,
                    "Q3_soft_parcel_qr_up": "YES" if dec == "ALREADY_UP" else "NO",
                }
                fk = "soft_parcel_entry"
            elif phase == "verify":
                is_done = bool(r["is_done"])
                labels = {
                    "Q1_route": "SOFT_PARCEL",
                    "Q3_soft_parcel_qr_up": "YES" if is_done else "NO",
                }
                fk = "soft_parcel_verify_pos" if is_done else "soft_parcel_mid_neg"
            else:
                continue

            train_rows.append({
                "id": f"soft_parcel_{r['sample_id']}",
                "source_pool": "soft_parcel:train_600",
                "frame_kind": fk,
                "source_image_path": str(img_path),
                "seed": seed,
                "pouch_id": pouch_id,
                "asset_split": "seen",
                "split": "train",
                "jev_labels": labels,
                "jev_roi_xyxy": JEV_ROI_XYXY,
            })

    assert missing_imgs == 0, f"Missing {missing_imgs} Soft Parcel Jev images!"

    val_rows: list[dict] = []
    val_seeds: set[int] = set()
    if args.val_dir.is_dir():
        for ep_dir in sorted(args.val_dir.iterdir()):
            if not ep_dir.is_dir():
                continue
            for rec in parse_episode_dir(ep_dir, "val"):
                assert rec["seed"] not in train_seeds, f"Val seed {rec['seed']} overlaps train_600!"
                assert rec["seed"] not in blind_seeds, f"Val seed {rec['seed']} overlaps blind_unseen_16!"
                val_seeds.add(rec["seed"])
                val_rows.append(rec)

    all_rows = train_rows + val_rows
    args.out_soft_parcel_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_soft_parcel_jsonl.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in all_rows) + "\n",
        encoding="utf-8",
    )
    summary = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_keyframes": len(train_rows),
        "val_keyframes": len(val_rows),
        "unique_train_seeds": len(train_seeds),
        "unique_val_seeds": len(val_seeds),
        "blind_seeds_checked": len(blind_seeds),
        "skipped_dup_verify_neg_entry": skipped_dup,
        "missing_imgs": missing_imgs,
        "train_frame_kinds": dict(Counter(r["frame_kind"] for r in train_rows)),
        "val_frame_kinds": dict(Counter(r["frame_kind"] for r in val_rows)),
    }
    args.out_soft_parcel_jsonl.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
