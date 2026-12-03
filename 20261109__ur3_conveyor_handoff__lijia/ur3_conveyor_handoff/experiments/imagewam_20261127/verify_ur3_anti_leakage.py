#!/usr/bin/env python3
"""Verify 0/14 held-out seed anti-leakage, disjoint train/val splits, and stats provenance."""
import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

HELD_OUT_SEEDS = {
    171901385,
    171902281,
    171902811,
    171903567,
    171904105,
    171904727,
    171904897,
    191800983,
    191901074,
    191901413,
    191903341,
    191905052,
    191905271,
    191906885,
}


def check_root(root: Path, name: str) -> set[int]:
    assert root.is_dir(), f"Missing dataset root: {root}"
    src = json.loads((root / "meta" / "source_episodes.json").read_text())
    seeds: set[int] = set()
    for ep in src:
        seed = int(ep["seed"])
        seeds.add(seed)
        assert seed not in HELD_OUT_SEEDS, f"LEAKAGE in {name}: seed {seed}"
        for k in ("run", "source"):
            val = str(ep.get(k, ""))
            for hs in HELD_OUT_SEEDS:
                assert str(hs) not in val, f"LEAKAGE in {name}.{k}: {hs} in {val}"
    for fn in ("episodes.jsonl", "episodes_stats.jsonl", "info.json", "tasks.jsonl"):
        txt = (root / "meta" / fn).read_text()
        hits = [hs for hs in HELD_OUT_SEEDS if str(hs) in txt]
        assert not hits, f"LEAKAGE in {name}/meta/{fn}: {hits}"
    print(f"[OK] {name}: {len(src)} episodes, 0/{len(HELD_OUT_SEEDS)} held-out seeds")
    return seeds


def verify_stats_from_train_only(train_root: Path, stats_json: Path) -> None:
    stats = json.loads(stats_json.read_text())
    assert stats.get("type") != "per_embodiment", "Expected single-embodiment 14D UR3 stats"
    ep_files = sorted((train_root / "data" / "chunk-000").glob("episode_*.parquet"))
    assert stats["num_episodes"] == len(ep_files) == 400, f"Unexpected num_episodes={stats['num_episodes']}"
    all_s, all_a = [], []
    for p in ep_files:
        tb = pq.read_table(p)
        all_s.append(np.stack(tb["observation.state"].to_pylist()))
        all_a.append(np.stack(tb["action"].to_pylist()))
    S = np.concatenate(all_s, axis=0)
    A = np.concatenate(all_a, axis=0)
    assert np.allclose(stats["state"]["default"]["global_min"], S.min(0), atol=1e-4)
    assert np.allclose(stats["state"]["default"]["global_max"], S.max(0), atol=1e-4)
    assert np.allclose(stats["action"]["default"]["global_min"], A.min(0), atol=1e-4)
    assert np.allclose(stats["action"]["default"]["global_max"], A.max(0), atol=1e-4)
    print(f"[OK] {stats_json}: strictly matches top_mixed_400_train ({len(ep_files)} eps, {len(S)} frames)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", required=True)
    ap.add_argument("--val-root", required=True)
    ap.add_argument("--stats-json", default=None)
    ap.add_argument("--require-disjoint", action="store_true")
    args = ap.parse_args()
    tr_seeds = check_root(Path(args.train_root), "train")
    va_seeds = check_root(Path(args.val_root), "val_monitor")
    overlap = tr_seeds & va_seeds
    if args.require_disjoint:
        assert not overlap, f"Train/val seed overlap: {overlap}"
        print(f"[OK] Train/val disjoint ({len(tr_seeds)} vs {len(va_seeds)} seeds)")
    else:
        print(
            f"[INFO] Train/val seed overlap={len(overlap)}/{len(va_seeds)} "
            f"(top_mixed_400_train_monitor is a training-monitor subset; 0/{len(HELD_OUT_SEEDS)} held-out seeds)"
        )
    if args.stats_json:
        verify_stats_from_train_only(Path(args.train_root), Path(args.stats_json))


if __name__ == "__main__":
    main()
