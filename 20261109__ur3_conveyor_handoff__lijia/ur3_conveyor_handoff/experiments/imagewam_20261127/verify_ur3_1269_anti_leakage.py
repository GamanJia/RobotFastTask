#!/usr/bin/env python3
"""Verify 0/26 held-out + blind12 seed anti-leakage for UR3 1269-episode dataset and caches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

HELD_OUT_14_SEEDS = {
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
BLIND_12_SEEDS = set(range(2026112801, 2026112813))
ALL_FORBIDDEN_26_SEEDS = HELD_OUT_14_SEEDS | BLIND_12_SEEDS
assert len(ALL_FORBIDDEN_26_SEEDS) == 26


def check_root(root: Path, name: str) -> tuple[int, set[int]]:
    assert root.is_dir(), f"Missing dataset root: {root}"
    meta_dir = root / "meta"
    seeds: set[int] = set()
    n_eps = 0

    src_path = meta_dir / "source_episodes.json"
    if src_path.is_file():
        src = json.loads(src_path.read_text())
        if isinstance(src, dict) and "episodes" in src:
            src = src["episodes"]
        n_eps = len(src)
        for ep in src:
            if "seed" in ep and ep["seed"] is not None:
                seed = int(ep["seed"])
                seeds.add(seed)
                assert seed not in ALL_FORBIDDEN_26_SEEDS, f"LEAKAGE in {name}: seed {seed}"
            for k in ("run", "source", "episode_id", "path"):
                val = str(ep.get(k, ""))
                for hs in ALL_FORBIDDEN_26_SEEDS:
                    assert str(hs) not in val, f"LEAKAGE in {name}.{k}: {hs} in {val}"

    for fn in ("episodes.jsonl", "episodes_stats.jsonl", "info.json", "tasks.jsonl"):
        p = meta_dir / fn
        if p.is_file():
            txt = p.read_text()
            hits = [hs for hs in ALL_FORBIDDEN_26_SEEDS if str(hs) in txt]
            assert not hits, f"LEAKAGE in {name}/meta/{fn}: {hits}"
            if fn == "episodes.jsonl" and n_eps == 0:
                n_eps = sum(1 for l in txt.splitlines() if l.strip())

    print(f"[OK] {name}: {n_eps} episodes ({len(seeds)} explicit seeds checked), 0/26 forbidden held-out/blind seeds")
    return n_eps, seeds


def verify_stats(train_root: Path, stats_json: Path, expected_eps: int) -> None:
    stats = json.loads(stats_json.read_text())
    assert stats.get("type") != "per_embodiment", "Expected single-embodiment 14D UR3 stats"
    ep_files = sorted((train_root / "data").rglob("episode_*.parquet"))
    assert len(ep_files) == expected_eps, f"Parquet count {len(ep_files)} != expected {expected_eps}"
    assert stats["num_episodes"] == len(ep_files), f"stats num_episodes={stats['num_episodes']} != {len(ep_files)}"
    all_s, all_a = [], []
    for p in ep_files:
        tb = pq.read_table(p, columns=["observation.state", "action"])
        all_s.append(np.stack(tb["observation.state"].to_pylist()))
        all_a.append(np.stack(tb["action"].to_pylist()))
    S = np.concatenate(all_s, axis=0)
    A = np.concatenate(all_a, axis=0)
    assert np.allclose(stats["state"]["default"]["global_min"], S.min(0), atol=1e-4)
    assert np.allclose(stats["state"]["default"]["global_max"], S.max(0), atol=1e-4)
    assert np.allclose(stats["action"]["default"]["global_min"], A.min(0), atol=1e-4)
    assert np.allclose(stats["action"]["default"]["global_max"], A.max(0), atol=1e-4)
    print(f"[OK] {stats_json}: strictly matches {train_root.name} ({len(ep_files)} eps, {len(S)} frames, 0/26 leakage)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", required=True, type=Path)
    ap.add_argument("--val-root", required=True, type=Path)
    ap.add_argument("--stats-json", default=None, type=Path)
    ap.add_argument("--nonidle-json", default=None, type=Path)
    args = ap.parse_args()

    n_tr, _ = check_root(args.train_root, "train_1269")
    check_root(args.val_root, "val_monitor")
    if args.stats_json:
        verify_stats(args.train_root, args.stats_json, n_tr)
    if args.nonidle_json:
        ni = json.loads(args.nonidle_json.read_text())
        eps = ni.get("episodes", ni)
        assert len(eps) == n_tr, f"nonidle episodes {len(eps)} != {n_tr}"
        print(f"[OK] {args.nonidle_json}: covers all {len(eps)} episodes")


if __name__ == "__main__":
    main()
