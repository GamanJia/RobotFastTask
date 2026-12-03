"""Generate leakage-free, balanced deterministic manifests for training & evaluation.

Produces:
  - manifests/train_600.json        (600 clean target episodes, ONLY 10 seen boxes, seeds 1000..1599)
      * 90  ALREADY_UP     (15%)
      * 210 VISIBLE_SIDE   (35%, balanced 70 LEFT / 70 FRONT / 70 RIGHT)
      * 300 OCCLUDED       (50%: 150 bottom + 150 occluded_side covering HANDOFF_ALREADY_UP & HANDOFF_FLIP_FROM_BOTTOM)
  - manifests/train_backup_120.json (disjoint backup seeds 2000..2119 if any rare physics episode needs replacement)
  - manifests/dev_seen_20.json      (locked 20-scene eval panel on 10 seen boxes, seeds 9000..9019)
  - manifests/blind_unseen_16.json  (locked 16-scene eval panel on 2 unseen boxes, seeds 9500..9515)
  - manifests/seed_audit.json       (proves 0 seed overlap across train / backup / dev_seen / blind_unseen)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from box_flip_expert import classify_main_cam_visibility, compute_flip_plan  # noqa: E402

CANONICAL_FACE_ROTS = {
    "up": Rotation.identity().as_matrix(),
    "bottom": Rotation.from_euler("x", 180.0, degrees=True).as_matrix(),
    "side_px": Rotation.from_euler("y", 90.0, degrees=True).as_matrix(),
    "side_mx": Rotation.from_euler("y", -90.0, degrees=True).as_matrix(),
    "side_py": Rotation.from_euler("x", -90.0, degrees=True).as_matrix(),
    "side_my": Rotation.from_euler("x", 90.0, degrees=True).as_matrix(),
}
BELT_TOP_Z = 1.02


def is_stable_face(size: np.ndarray, face_name: str) -> bool:
    Rm = CANONICAL_FACE_ROTS[face_name]
    iv = int(np.argmax(np.abs(Rm[2, :])))
    other = [float(size[i]) for i in range(3) if i != iv]
    return bool(float(size[iv]) / min(other) <= 1.75)


def sample_spec(
    catalog: dict,
    box_id: str,
    target_bucket: str,
    seed: int,
    out_root: Path,
    drop_x_range: tuple[float, float] = (-0.34, -0.315),
    drop_y_range: tuple[float, float] = (0.30, 0.34),
) -> dict:
    """Rejection-sample (face, yaw, drop_x, drop_y) deterministically matching exact target_bucket."""
    rng = np.random.default_rng(seed)
    box_meta = catalog["boxes"][box_id]
    size = np.array(box_meta["size_xyz_m"], dtype=float)
    stable_sides = [f for f in ("side_px", "side_mx", "side_py", "side_my") if is_stable_face(size, f)] or ["side_py", "side_my"]

    for _ in range(4000):
        drop_x = round(float(rng.uniform(*drop_x_range)), 4)
        drop_y = round(float(rng.uniform(*drop_y_range)), 4)
        yaw_deg = round(float(rng.uniform(0.0, 360.0)), 2)

        if target_bucket == "ALREADY_UP":
            face = "up"
        elif target_bucket == "OCCLUDED_BOTTOM":
            face = "bottom"
        else:
            face = str(rng.choice(stable_sides))

        R_init = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ CANONICAL_FACE_ROTS[face]
        iv = int(np.argmax(np.abs(R_init[2, :])))
        pos = np.array([drop_x, drop_y, BELT_TOP_Z + float(size[iv]) / 2.0], dtype=float)
        vis = classify_main_cam_visibility(pos, R_init, size)

        ok = False
        if target_bucket == "ALREADY_UP":
            ok = vis["stage1_decision"] == "ALREADY_UP"
        elif target_bucket == "OCCLUDED_BOTTOM":
            ok = vis["stage1_decision"] == "OCCLUDED_REVEAL" and vis["occluded_reason"] == "bottom"
        elif target_bucket in ("VISIBLE_SIDE_LEFT", "VISIBLE_SIDE_FRONT", "VISIBLE_SIDE_RIGHT"):
            # Keep comfortable 4-deg margin inside 58-deg visibility boundary so pixel check never flips it!
            ok = vis["stage1_decision"] == target_bucket and vis["qr_cam_angle_deg"] <= 54.0
        elif target_bucket == "OCCLUDED_SIDE_UP":
            if vis["stage1_decision"] == "OCCLUDED_REVEAL" and vis["occluded_reason"] == "occluded_side" and vis["qr_cam_angle_deg"] >= 63.0:
                pl = compute_flip_plan(pos, R_init, size, BELT_TOP_Z)
                ok = pl.stage2_decision == "HANDOFF_ALREADY_UP"
        elif target_bucket == "OCCLUDED_SIDE_BOTTOM":
            if vis["stage1_decision"] == "OCCLUDED_REVEAL" and vis["occluded_reason"] == "occluded_side" and vis["qr_cam_angle_deg"] >= 63.0:
                pl = compute_flip_plan(pos, R_init, size, BELT_TOP_Z)
                ok = pl.stage2_decision == "HANDOFF_FLIP_FROM_BOTTOM"
        elif target_bucket == "OCCLUDED_SIDE_ANY":
            if vis["stage1_decision"] == "OCCLUDED_REVEAL" and vis["occluded_reason"] == "occluded_side" and vis["qr_cam_angle_deg"] >= 63.0:
                ok = True

        if ok:
            pl = compute_flip_plan(pos, R_init, size, BELT_TOP_Z)
            ep_name = f"ep_{seed:04d}_{box_id}_{face}"
            return {
                "episode_name": ep_name,
                "out": str((out_root / ep_name).resolve()),
                "seed": int(seed),
                "box_id": box_id,
                "asset_split": box_meta["split"],
                "qr_init": face,
                "yaw_deg": yaw_deg,
                "drop_x": drop_x,
                "drop_y": drop_y,
                "target_bucket": target_bucket,
                "expected_stage1": pl.stage1_decision,
                "expected_stage2": pl.stage2_decision,
                "expected_qr_cam_angle_deg": vis["qr_cam_angle_deg"],
            }

    raise RuntimeError(f"Failed to sample {target_bucket} for {box_id} seed={seed}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", type=Path, default=PROJECT_ROOT / "configs/box_catalog.json")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "manifests")
    ap.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "runs/dataset_v2")
    ap.add_argument("--num-shards", type=int, default=4)
    args = ap.parse_args()

    catalog = json.loads(args.catalog.read_text())
    seen_ids: list[str] = catalog["seen_ids"]
    unseen_ids: list[str] = catalog["unseen_ids"]
    assert len(seen_ids) == 10 and len(unseen_ids) == 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_runs = args.runs_root / "train_600"
    backup_runs = args.runs_root / "train_backup"
    dev_runs = args.runs_root / "dev_seen_20"
    blind_runs = args.runs_root / "blind_unseen_16"

    # 1. Build EXACT 600-episode seen training manifest (seeds 1000..1599):
    #    90 ALREADY_UP (9/box)
    #    210 VISIBLE_SIDE (21/box: 7 LEFT, 7 FRONT, 7 RIGHT -> 70/70/70 total!)
    #    150 OCCLUDED_BOTTOM (15/box)
    #    150 OCCLUDED_SIDE (15/box: 9 OCCLUDED_SIDE_UP + 6 OCCLUDED_SIDE_BOTTOM -> 90/60 total!)
    train_plan: list[tuple[str, str]] = []
    for box_id in seen_ids:
        train_plan.extend([(box_id, "ALREADY_UP")] * 9)
        train_plan.extend([(box_id, "VISIBLE_SIDE_LEFT")] * 7)
        train_plan.extend([(box_id, "VISIBLE_SIDE_FRONT")] * 7)
        train_plan.extend([(box_id, "VISIBLE_SIDE_RIGHT")] * 7)
        train_plan.extend([(box_id, "OCCLUDED_BOTTOM")] * 15)
        train_plan.extend([(box_id, "OCCLUDED_SIDE_UP")] * 9)
        train_plan.extend([(box_id, "OCCLUDED_SIDE_BOTTOM")] * 6)
    assert len(train_plan) == 600
    # Deterministic interleave so all shards get identical box & bucket diversity
    perm = np.random.default_rng(20261130).permutation(len(train_plan))
    train_specs = [
        sample_spec(catalog, train_plan[i][0], train_plan[i][1], seed=1000 + idx, out_root=train_runs)
        for idx, i in enumerate(perm)
    ]

    # 2. Backup pool (120 seen episodes, seeds 2000..2119) for instant clean replacement if any rare flake occurs
    backup_buckets = (
        ["ALREADY_UP"] * 18
        + ["VISIBLE_SIDE_LEFT"] * 14
        + ["VISIBLE_SIDE_FRONT"] * 14
        + ["VISIBLE_SIDE_RIGHT"] * 14
        + ["OCCLUDED_BOTTOM"] * 30
        + ["OCCLUDED_SIDE_UP"] * 18
        + ["OCCLUDED_SIDE_BOTTOM"] * 12
    )
    backup_specs = [
        sample_spec(catalog, seen_ids[i % len(seen_ids)], bkt, seed=2000 + i, out_root=backup_runs)
        for i, bkt in enumerate(backup_buckets)
    ]

    # 3. Locked dev_seen_20 eval panel (10 seen boxes x 2 each = 20, seeds 9000..9019)
    #    4 ALREADY_UP, 6 VISIBLE_SIDE (2L/2F/2R), 5 OCCLUDED_BOTTOM, 5 OCCLUDED_SIDE (3 UP / 2 BOTTOM)
    dev_buckets = (
        ["ALREADY_UP"] * 4
        + ["VISIBLE_SIDE_LEFT"] * 2
        + ["VISIBLE_SIDE_FRONT"] * 2
        + ["VISIBLE_SIDE_RIGHT"] * 2
        + ["OCCLUDED_BOTTOM"] * 5
        + ["OCCLUDED_SIDE_UP"] * 3
        + ["OCCLUDED_SIDE_BOTTOM"] * 2
    )
    dev_specs = [
        sample_spec(catalog, seen_ids[i % len(seen_ids)], bkt, seed=9000 + i, out_root=dev_runs)
        for i, bkt in enumerate(dev_buckets)
    ]

    # 4. Locked blind_unseen_16 eval panel (2 unseen boxes x 8 each = 16, seeds 9500..9515)
    #    4 ALREADY_UP, 4 VISIBLE_SIDE (1L/2F/1R), 4 OCCLUDED_BOTTOM, 4 OCCLUDED_SIDE (2 UP / 2 BOTTOM)
    blind_buckets = (
        ["ALREADY_UP"] * 4
        + ["VISIBLE_SIDE_LEFT", "VISIBLE_SIDE_FRONT", "VISIBLE_SIDE_FRONT", "VISIBLE_SIDE_RIGHT"]
        + ["OCCLUDED_BOTTOM"] * 4
        + ["OCCLUDED_SIDE_UP"] * 2
        + ["OCCLUDED_SIDE_BOTTOM"] * 2
    )
    blind_specs = [
        sample_spec(catalog, unseen_ids[i % len(unseen_ids)], bkt, seed=9500 + i, out_root=blind_runs)
        for i, bkt in enumerate(blind_buckets)
    ]

    # Verify strict 0 seed overlap & asset split integrity!
    sets = {
        "train_600": {s["seed"] for s in train_specs},
        "train_backup_120": {s["seed"] for s in backup_specs},
        "dev_seen_20": {s["seed"] for s in dev_specs},
        "blind_unseen_16": {s["seed"] for s in blind_specs},
    }
    overlaps = {}
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = sorted(sets[names[i]] & sets[names[j]])
            overlaps[f"{names[i]}_vs_{names[j]}"] = inter
            assert len(inter) == 0, f"Seed overlap detected: {names[i]} vs {names[j]}: {inter}"
    assert all(s["asset_split"] == "seen" for s in train_specs)
    assert all(s["asset_split"] == "seen" for s in dev_specs)
    assert all(s["asset_split"] == "unseen" for s in blind_specs)

    def summarize(specs: list[dict]) -> dict:
        s1: dict[str, int] = {}
        s2: dict[str, int] = {}
        bkt: dict[str, int] = {}
        for s in specs:
            s1[s["expected_stage1"]] = s1.get(s["expected_stage1"], 0) + 1
            if s["expected_stage2"]:
                s2[s["expected_stage2"]] = s2.get(s["expected_stage2"], 0) + 1
            bkt[s["target_bucket"]] = bkt.get(s["target_bucket"], 0) + 1
        return {"count": len(specs), "stage1": s1, "stage2": s2, "buckets": bkt}

    for fname, specs in [
        ("train_600.json", train_specs),
        ("train_backup_120.json", backup_specs),
        ("dev_seen_20.json", dev_specs),
        ("blind_unseen_16.json", blind_specs),
    ]:
        payload = {"summary": summarize(specs), "episodes": specs}
        (args.out_dir / fname).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    # Also build N worker shards covering train_600 + dev_seen_20 + blind_unseen_16 = 636 episodes!
    all_target = train_specs + dev_specs + blind_specs
    shards_dir = args.out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    for k in range(args.num_shards):
        shard_eps = all_target[k :: args.num_shards]
        (shards_dir / f"shard_{k}.json").write_text(
            json.dumps({"shard": k, "count": len(shard_eps), "episodes": shard_eps}, indent=2, ensure_ascii=False) + "\n"
        )

    audit = {
        "train_600": summarize(train_specs),
        "train_backup_120": summarize(backup_specs),
        "dev_seen_20": summarize(dev_specs),
        "blind_unseen_16": summarize(blind_specs),
        "seed_overlaps": overlaps,
        "zero_seed_overlap": True,
        "train_seen_only": True,
        "unseen_isolated_to_blind_eval": True,
    }
    (args.out_dir / "seed_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
