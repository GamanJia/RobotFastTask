"""Build leakage-free deterministic manifests for ur3_conveyor_soft_parcel (2-sided FEM soft pouches).

Splits (strictly zero seed overlap & strict seen/unseen isolation):
  - train_600.json        (10 seen ONLY, seeds 1000..1599): 120 ALREADY_UP (20%) + 480 FACE_DOWN_FLIP (80%)
  - train_backup_120.json (10 seen ONLY, seeds 2000..2119): 24 ALREADY_UP + 96 FACE_DOWN_FLIP
  - dev_seen_20.json      (10 seen ONLY, seeds 9000..9019): 4 ALREADY_UP + 16 FACE_DOWN_FLIP
  - blind_unseen_16.json  (2 unseen ONLY, seeds 9500..9515): 4 ALREADY_UP + 12 FACE_DOWN_FLIP
  - seed_audit.json       (zero-overlap & split isolation certificate)
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_entries(
    pouch_ids: list[str],
    split_name: str,
    asset_split: str,
    n_up: int,
    n_down: int,
    seed_start: int,
    out_root: Path,
) -> list[dict]:
    entries = []
    # Interleave UP and DOWN smoothly across all pouches & stratified yaws
    tags = ["up"] * n_up + ["down"] * n_down
    rng_shuf = np.random.default_rng(seed_start + 99991)
    order = rng_shuf.permutation(len(tags))
    tags = [tags[i] for i in order]

    for idx, face in enumerate(tags):
        seed = seed_start + idx
        rng = np.random.default_rng(seed)
        pid = pouch_ids[idx % len(pouch_ids)]
        yaw_deg = round(float(rng.uniform(0.0, 360.0)), 2)
        drop_x = round(float(rng.uniform(-0.338, -0.322)), 4)
        drop_y = round(float(rng.uniform(0.305, 0.335)), 4)
        ep_name = f"ep_{seed}_{pid}_{face}"
        entries.append({
            "episode_name": ep_name,
            "out": str((out_root / ep_name).resolve()),
            "seed": seed,
            "pouch_id": pid,
            "asset_split": asset_split,
            "face_init": face,
            "yaw_deg": yaw_deg,
            "drop_x": drop_x,
            "drop_y": drop_y,
            "target_bucket": "ALREADY_UP" if face == "up" else "FACE_DOWN_FLIP",
        })
    return entries


def main() -> None:
    catalog = json.loads((PROJECT_ROOT / "configs/pouch_catalog.json").read_text())
    seen_ids = list(catalog["seen_ids"])
    unseen_ids = list(catalog["unseen_ids"])
    assert len(seen_ids) == 10 and len(unseen_ids) == 2

    runs_root = PROJECT_ROOT / "runs/dataset_v1"
    mroot = PROJECT_ROOT / "manifests"
    sdir = mroot / "shards"
    sdir.mkdir(parents=True, exist_ok=True)

    train_600 = make_entries(seen_ids, "train_600", "seen", 120, 480, 1000, runs_root / "train_600")
    backup_120 = make_entries(seen_ids, "train_backup", "seen", 24, 96, 2000, runs_root / "train_backup")
    dev_seen_20 = make_entries(seen_ids, "dev_seen_20", "seen", 4, 16, 9000, runs_root / "dev_seen_20")
    blind_unseen_16 = make_entries(unseen_ids, "blind_unseen_16", "unseen", 4, 12, 9500, runs_root / "blind_unseen_16")

    def save(path: Path, split: str, eps: list[dict]) -> None:
        path.write_text(json.dumps({
            "split": split,
            "count": len(eps),
            "bucket_counts": dict(Counter(e["target_bucket"] for e in eps)),
            "pouch_counts": dict(Counter(e["pouch_id"] for e in eps)),
            "episodes": eps,
        }, indent=2, ensure_ascii=False) + "\n")

    save(mroot / "train_600.json", "train_600", train_600)
    save(mroot / "train_backup_120.json", "train_backup_120", backup_120)
    save(mroot / "dev_seen_20.json", "dev_seen_20", dev_seen_20)
    save(mroot / "blind_unseen_16.json", "blind_unseen_16", blind_unseen_16)

    for i in range(4):
        save(sdir / f"train_shard_{i}.json", f"train_shard_{i}", train_600[i::4])
    save(sdir / "eval_36.json", "eval_36", dev_seen_20 + blind_unseen_16)

    s_tr = {e["seed"] for e in train_600}
    s_bk = {e["seed"] for e in backup_120}
    s_dv = {e["seed"] for e in dev_seen_20}
    s_un = {e["seed"] for e in blind_unseen_16}
    audit = {
        "train_600_count": len(train_600),
        "backup_120_count": len(backup_120),
        "dev_seen_20_count": len(dev_seen_20),
        "blind_unseen_16_count": len(blind_unseen_16),
        "zero_seed_overlap": (
            len(s_tr & s_bk) == 0 and len(s_tr & s_dv) == 0 and len(s_tr & s_un) == 0
            and len(s_bk & s_dv) == 0 and len(s_bk & s_un) == 0 and len(s_dv & s_un) == 0
        ),
        "train_seen_only": all(e["pouch_id"] in seen_ids for e in train_600 + backup_120),
        "unseen_isolated_to_blind_eval": all(e["pouch_id"] in unseen_ids for e in blind_unseen_16),
    }
    assert all(v is True for k, v in audit.items() if isinstance(v, bool)), audit
    (mroot / "seed_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("Manifests generated cleanly:", json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
