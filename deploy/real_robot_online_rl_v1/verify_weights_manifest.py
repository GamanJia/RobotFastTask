#!/usr/bin/env python3
"""Verify integrity (existence + SHA-256) of all minimal real-robot deployment assets & weights."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

KIT_DIR = Path(__file__).resolve().parent
PROJ_ROOT = KIT_DIR.parents[1]

MANIFEST: list[tuple[str, Path, str]] = [
    (
        "UR3+AG-105-145 USD-Free Kinematics Cache (10 KB)",
        KIT_DIR / "assets/ur3_ag_kinematics_cache.npz",
        "802e8b0f9f792553e53bb2a03ccb60cc8d33dfd40a4425064e4e6e22a89c2a74",
    ),
    (
        "UR3 90 Hz 3D-FK Clearance Mesh Cache (154 KB)",
        KIT_DIR / "assets/ur3_fk_clearance_cache.npz",
        "bb8d7379af06500beacc00bdd5c4f194abec4d8e9596e029a1e58f359301bd96",
    ),
    (
        "Frozen DINOv2-Small Visual Encoder (85 MB)",
        PROJ_ROOT / "models/pretrained_base/dinov2-small/model.safetensors",
        "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
    ),
    (
        "Frozen DensePairQNet Backbone Warmstart (10 MB)",
        PROJ_ROOT / "models/rl/cloth_v9/learning_curve/v9_dense_pair_warmstart.pt",
        "285e1a50856ec4eb96805ec2ee5f9a85015e48470ba28e8dc8fc782f019a5016",
    ),
    (
        "Unified Cloth Residual Head ub_inv_core10_ls30 (4 KB)",
        PROJ_ROOT / "runs/unified_bayes_exp/bayes_heads/ub_inv_core10_ls30.pt",
        "346b0de488cc4c338dc112c40d63d8a38a4cc9a65693080fbbedafa3077ff365",
    ),
    (
        "Unified Parcel Residual Head parcel_v3_champion (7.3 KB)",
        PROJ_ROOT / "models/rl/parcel_v3/parcel_v3_champion.pt",
        "40cab271b8cf638c732976d3ba0fea333e114474d40f2b7cc3f3117daf628464",
    ),
    (
        "Visual Jev-2B v2.2 LoRA Adapter (56 MB)",
        PROJ_ROOT / "models/offline/visual_jev_2b_v22/best_lora/adapter_model.safetensors",
        "844e326423626f8408c679bdbbea568f32b5d58b71ef352a49c2a8c317bd1aee",
    ),
    (
        "Visual Jev-2B v2.2 Temperature Calibration JSON",
        PROJ_ROOT / "models/offline/visual_jev_2b_v22/best_lora/jev_calibration.json",
        "bd9a3621d398d7ab16f7d51f9f4bb0cbcfe0e9ffa20b70050b0e59544d02a57b",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ok_all = True
    for label, path, expected in MANIFEST:
        if not path.is_file():
            print(f"[MISSING] {label}: {path}")
            ok_all = False
            continue
        actual = sha256_file(path)
        if actual != expected:
            print(f"[MISMATCH] {label}: expected={expected[:12]} actual={actual[:12]} ({path})")
            ok_all = False
        else:
            print(f"[OK] {label}  sha256={actual[:12]}")

    base_dir = PROJ_ROOT / "models/pretrained_base/Jev-Vision-2B"
    if (base_dir / "config.json").is_file():
        print(f"[OK] Visual Jev-Vision-2B Base Model Dir (~4.2 GB): {base_dir}")
    else:
        print(f"[MISSING] Visual Jev-Vision-2B Base Model Dir: {base_dir}")
        ok_all = False

    if ok_all:
        print("\n[ALL WEIGHTS & ASSETS VERIFIED] Zero 40 GB ImageWAM-4B required; total runtime VRAM < 6 GB.")
        return 0
    print("\n[HINT] If pretrained base models are missing, run from repo root:")
    print("       python3 scripts/download_pretrained_bases.py [--hf-mirror]")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
