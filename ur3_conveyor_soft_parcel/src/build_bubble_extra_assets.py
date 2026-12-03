#!/usr/bin/env python3
"""Additive builder for 2 new SEEN flat bubble mailer assets + P1 bubble_extra_150 candidate manifest.

Does NOT modify existing configs/pouch_catalog.json, existing assets/pouches/*, or any existing manifests.
Strictly excludes unseen_orange_poly & unseen_lavender_bubble and all existing seeds.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from build_soft_pouches import (
    ATLAS_H,
    ATLAS_W,
    DEFAULT_CATALOG_PATH,
    PROJECT_ROOT,
    TILE_PX,
    PouchSpec,
    build_tet_mesh_geometry,
    build_visual_pillow_mesh,
    paste_thermal_waybill,
    render_bag_base_tile,
    write_pouch_usd,
)

EXTRA_BUBBLE_SPECS: tuple[PouchSpec, ...] = (
    PouchSpec(
        pouch_id="bubble_sky_flat",
        display_name="天蓝磨砂扁平气泡袋 (扁)",
        split="seen",
        length_m=0.178, width_m=0.116, thickness_center_m=0.038, thickness_edge_m=0.019,
        mass_kg=0.18,
        youngs_modulus_pa=104000.0, poissons_ratio=0.36,
        static_friction=2.15, dynamic_friction=1.80, elasticity_damping=0.10,
        bag_kind="bubble_white", base_rgb=(156, 192, 224), accent_rgb=(28, 72, 132),
        roughness=0.60, specular_tint=0.13, wrinkle_amp_m=0.0017,
        label_style="waybill_h", carrier_tag="SKY-PAD", routing_code="SZ-912-M",
        label_scale=0.58, label_offset_uv=(0.01, -0.01), label_tilt_deg=1.4,
    ),
    PouchSpec(
        pouch_id="bubble_sage_flat",
        display_name="浅绿磨砂加韧气泡袋 (扁)",
        split="seen",
        length_m=0.184, width_m=0.118, thickness_center_m=0.041, thickness_edge_m=0.020,
        mass_kg=0.19,
        youngs_modulus_pa=112000.0, poissons_ratio=0.36,
        static_friction=2.35, dynamic_friction=2.00, elasticity_damping=0.11,
        bag_kind="bubble_white", base_rgb=(166, 198, 172), accent_rgb=(36, 92, 56),
        roughness=0.64, specular_tint=0.11, wrinkle_amp_m=0.0018,
        label_style="waybill_banner", carrier_tag="SAG-ENV", routing_code="HZ-934-N",
        label_scale=0.58, label_offset_uv=(-0.01, 0.01), label_tilt_deg=-1.2,
    ),
)

BUBBLE_SEEN_IDS = ("bubble_kraft_m", "bubble_white_flat", "bubble_sky_flat", "bubble_sage_flat")


def main() -> None:
    base_catalog = json.loads(DEFAULT_CATALOG_PATH.read_text())
    out_dir = PROJECT_ROOT / "assets" / "pouches_bubble_extra"
    out_dir.mkdir(parents=True, exist_ok=True)

    qr_det = cv2.QRCodeDetector()
    pouches = dict(base_catalog["pouches"])
    seen_ids = list(base_catalog["seen_ids"])

    for idx, spec in enumerate(EXTRA_BUBBLE_SPECS):
        pdir = out_dir / spec.pouch_id
        pdir.mkdir(parents=True, exist_ok=True)
        seed = 6100 + idx * 131
        rng = np.random.default_rng(seed)
        rng_params = {
            "ph1": float(rng.uniform(0, 6.28)),
            "ph2": float(rng.uniform(0, 6.28)),
            "ph3": float(rng.uniform(0, 6.28)),
            "w1": float(rng.uniform(0, 6.28)),
            "w2": float(rng.uniform(0, 6.28)),
            "w3": float(rng.uniform(0, 6.28)),
        }
        front_raw = render_bag_base_tile(spec, seed, is_back=False)
        front_img, payload = paste_thermal_waybill(front_raw, spec, seed)
        back_img = render_bag_base_tile(spec, seed + 500, is_back=True)

        dec_f, _, _ = qr_det.detectAndDecode(cv2.cvtColor(np.asarray(front_img), cv2.COLOR_RGB2BGR))
        dec_b, _, _ = qr_det.detectAndDecode(cv2.cvtColor(np.asarray(back_img), cv2.COLOR_RGB2BGR))
        assert dec_f == payload, f"{spec.pouch_id}: front QR decode failed"
        assert not dec_b, f"{spec.pouch_id}: back face false QR detection"

        atlas = Image.new("RGB", (ATLAS_W, ATLAS_H))
        atlas.paste(front_img, (0, 0))
        atlas.paste(back_img, (TILE_PX, 0))
        atlas_path = pdir / "texture_atlas.png"
        atlas.save(atlas_path)
        front_img.save(pdir / "face_front_qr.png")
        back_img.save(pdir / "face_back_blank.png")

        tet_geo = build_tet_mesh_geometry(spec, rng_params)
        vis_geo = build_visual_pillow_mesh(spec, rng_params)
        usd_path = pdir / "pouch.usdc"
        mesh_stats = write_pouch_usd(usd_path, "./texture_atlas.png", spec, tet_geo, vis_geo)

        np.savez_compressed(
            pdir / "sim_meta.npz",
            rest_points=tet_geo["points"],
            tets=tet_geo["tets"],
            top_nodes=np.asarray(tet_geo["top_nodes"], dtype=np.int32),
            bot_nodes=np.asarray(tet_geo["bot_nodes"], dtype=np.int32),
            left_end_nodes=np.asarray(tet_geo["left_end_nodes"], dtype=np.int32),
            right_end_nodes=np.asarray(tet_geo["right_end_nodes"], dtype=np.int32),
        )
        meta = {
            **asdict(spec),
            "size_xyz_m": [spec.length_m, spec.width_m, spec.thickness_center_m],
            "usd_path": str(usd_path.resolve()),
            "sim_meta_path": str((pdir / "sim_meta.npz").resolve()),
            "texture_path": str(atlas_path.resolve()),
            "qr_payload": payload,
            "qr_verified_front": True,
            "qr_verified_back_blank": True,
            "mesh_stats": mesh_stats,
            "usd_sha256": hashlib.sha256(usd_path.read_bytes()).hexdigest()[:16],
        }
        (pdir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        pouches[spec.pouch_id] = meta
        if spec.pouch_id not in seen_ids:
            seen_ids.append(spec.pouch_id)
        print(f"Built {spec.pouch_id:20s} [seen] {spec.length_m*100:.1f}x{spec.width_m*100:.1f}x{spec.thickness_center_m*100:.1f}cm E={spec.youngs_modulus_pa/1e3:.0f}kPa QR=OK")

    extra_catalog_path = PROJECT_ROOT / "configs" / "pouch_catalog_bubble_extra.json"
    extra_catalog = {
        **base_catalog,
        "total_pouches": len(pouches),
        "seen_ids": seen_ids,
        "bubble_extra_seen_ids": list(BUBBLE_SEEN_IDS),
        "pouches": pouches,
    }
    extra_catalog_path.write_text(json.dumps(extra_catalog, indent=2, ensure_ascii=False) + "\n")

    # Build 260 strictly FACE_DOWN_FLIP candidate episodes (seeds 5000..5259, zero overlap with all existing seeds)
    used_seeds = set()
    for mf in ("train_600.json", "train_backup_120.json", "train_backup_extra_240.json", "dev_seen_20.json", "blind_unseen_16.json"):
        p = PROJECT_ROOT / "manifests" / mf
        if p.exists():
            d = json.loads(p.read_text())
            used_seeds.update(int(e["seed"]) for e in d["episodes"])

    out_root = PROJECT_ROOT / "runs" / "bubble_extra_150"
    entries = []
    n_cands = 260
    seed_start = 5000
    for idx in range(n_cands):
        seed = seed_start + idx
        assert seed not in used_seeds, f"Seed collision {seed}!"
        rng = np.random.default_rng(seed)
        pid = BUBBLE_SEEN_IDS[idx % len(BUBBLE_SEEN_IDS)]
        assert pid not in base_catalog["unseen_ids"], f"Unseen leak {pid}!"
        yaw_deg = round(float(rng.uniform(0.0, 360.0)), 2)
        drop_x = round(float(rng.uniform(-0.338, -0.322)), 4)
        drop_y = round(float(rng.uniform(0.305, 0.335)), 4)
        ep_name = f"ep_{seed}_{pid}_down"
        entries.append({
            "episode_name": ep_name,
            "out": str((out_root / ep_name).resolve()),
            "seed": seed,
            "pouch_id": pid,
            "asset_split": "seen",
            "face_init": "down",
            "yaw_deg": yaw_deg,
            "drop_x": drop_x,
            "drop_y": drop_y,
            "target_bucket": "FACE_DOWN_FLIP",
        })

    cand_manifest = PROJECT_ROOT / "manifests" / "bubble_extra_260_candidates.json"
    cand_manifest.write_text(json.dumps({
        "split": "bubble_extra_260_candidates",
        "catalog": str(extra_catalog_path.resolve()),
        "count": len(entries),
        "seed_range": [seed_start, seed_start + n_cands - 1],
        "zero_overlap_verified": True,
        "bucket_counts": dict(Counter(e["target_bucket"] for e in entries)),
        "pouch_counts": dict(Counter(e["pouch_id"] for e in entries)),
        "episodes": entries,
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote catalog -> {extra_catalog_path}")
    print(f"Wrote 260 candidate manifest -> {cand_manifest} ({dict(Counter(e['pouch_id'] for e in entries))})")


if __name__ == "__main__":
    main()
