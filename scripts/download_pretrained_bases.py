#!/usr/bin/env python3
"""Download the two public HuggingFace pretrained base models required by RobotFastTask.

Models downloaded (total ~4.3 GB; custom trained weights ~65 MB are already included in git):
  1. facebook/dinov2-small             (~85 MB)  -> models/pretrained_base/dinov2-small
  2. IntelligenceLab/Jev-Vision-2B     (~4.2 GB) -> models/pretrained_base/Jev-Vision-2B

Examples:
  # Standard download (full dual-task Visual Jev-2B + Online RL)
  python3 scripts/download_pretrained_bases.py

  # Mainland China mirror (fast & reliable)
  python3 scripts/download_pretrained_bases.py --hf-mirror

  # Lightweight cloth-only tabletop mode (downloads only 85 MB dinov2-small)
  python3 scripts/download_pretrained_bases.py --cloth-only --hf-mirror
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = REPO_ROOT / "models" / "pretrained_base"

MODELS = [
    ("dinov2-small", "facebook/dinov2-small", "~85 MB", True),
    ("Jev-Vision-2B", "IntelligenceLab/Jev-Vision-2B", "~4.2 GB", False),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--hf-mirror",
        action="store_true",
        help="Use https://hf-mirror.com as HF_ENDPOINT for faster download in mainland China",
    )
    ap.add_argument(
        "--endpoint",
        type=str,
        default=None,
        help="Custom HuggingFace endpoint URL (overrides --hf-mirror)",
    )
    ap.add_argument(
        "--cloth-only",
        action="store_true",
        help="Only download facebook/dinov2-small (~85 MB); skip 4.2 GB Jev-Vision-2B",
    )
    ap.add_argument(
        "--token",
        type=str,
        default=os.environ.get("HF_TOKEN") or None,
        help="Optional HuggingFace access token",
    )
    args = ap.parse_args()

    if args.endpoint:
        os.environ["HF_ENDPOINT"] = args.endpoint
    elif args.hf_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "[ERROR] huggingface_hub is not installed. Run: pip install huggingface_hub",
            file=sys.stderr,
        )
        return 1

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    print(f"[INFO] Downloading base models via {endpoint} into {BASE_DIR}")
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    for folder_name, repo_id, size_hint, is_cloth_req in MODELS:
        if args.cloth_only and not is_cloth_req:
            print(f"[SKIP] {repo_id} ({size_hint}) skipped due to --cloth-only")
            continue
        local_dir = BASE_DIR / folder_name
        print(f"\n[DOWNLOAD] {repo_id} ({size_hint}) -> {local_dir}")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            token=args.token,
            ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*"],
        )
        print(f"[OK] Ready: {local_dir}")

    print("\n[DONE] Next step: run integrity & 12-test standalone self-check:")
    print("  cd deploy/real_robot_online_rl_v1")
    print("  python3 verify_weights_manifest.py")
    print('  CUDA_VISIBLE_DEVICES="" python3 verify_real_kit_e2e.py')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
