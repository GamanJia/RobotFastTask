"""Procedural 2-sided soft courier pouch (FEM volume deformable) asset generator.

Generates 12 diverse realistic soft poly-mailers & padded bubble envelopes
(10 `seen` + 2 `unseen`, inspired by real express sorting soft bags):
  - Strictly 2-sided: ONLY front (`+Z`) carries a white thermal shipping waybill
    sticker with scannable 2D QR code & 1D barcode; back (`-Z`) is completely blank
    with realistic heat-seal flap seam & poly-bag wrinkles (0 stickers/QR).
  - Authentic 3D stuffed pillow-bag silhouette: plump organic middle (`2.8–5.0 cm`),
    pinched heat-sealed perimeter flange (`0.9–1.2 cm`), multi-octave plastic folds
    & satin/glossy LDPE or matte kraft bubble-mailer PBR appearance.
  - Pre-tetrahedralized `UsdGeom.TetMesh` (`sim_mesh`: 9x7x3 = 189 nodes, 480 strictly
    positive-volume Kuhn tetrahedra) + high-resolution watertight `UsdGeom.Mesh`
    (`vis_mesh`: ~2,500 verts, smooth normals & 2-sided UV atlas) ready for native
    IsaacLab 6.1 / PhysX 5.4 `DeformableObjectCfg` volume FEM simulation!
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASSETS_DIR = PROJECT_ROOT / "assets" / "pouches"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "configs" / "pouch_catalog.json"

TILE_PX = 1024
ATLAS_W = TILE_PX * 2  # 2048: [0, 1024) = front (+Z) with waybill, [1024, 2048) = blank back (-Z)
ATLAS_H = TILE_PX      # 1024


@dataclass(frozen=True)
class PouchSpec:
    pouch_id: str
    display_name: str
    split: str  # "seen" or "unseen"
    # Overall pouch footprint (Lx, Ly) and thickness (Lz_center, Lz_edge) in metres
    length_m: float
    width_m: float
    thickness_center_m: float
    thickness_edge_m: float
    mass_kg: float
    # FEM volume deformable properties (Pa & friction)
    youngs_modulus_pa: float
    poissons_ratio: float
    static_friction: float
    dynamic_friction: float
    elasticity_damping: float
    # Visual appearance
    bag_kind: str  # "poly_ldpe" or "bubble_kraft" or "bubble_white"
    base_rgb: tuple[int, int, int]
    accent_rgb: tuple[int, int, int]
    roughness: float
    specular_tint: float
    wrinkle_amp_m: float
    label_style: str  # "waybill_h", "waybill_v", "waybill_banner", "waybill_compact"
    carrier_tag: str
    routing_code: str
    label_scale: float = 0.56
    label_offset_uv: tuple[float, float] = (0.0, 0.0)
    label_tilt_deg: float = 0.0


POUCH_SPECS: tuple[PouchSpec, ...] = (
    # ---------------- 10 SEEN SOFT COURIER POUCHES ----------------
    PouchSpec(
        pouch_id="poly_white_m",
        display_name="白色鼓肚塑料快递袋 (中)",
        split="seen",
        length_m=0.185, width_m=0.120, thickness_center_m=0.048, thickness_edge_m=0.024,
        mass_kg=0.22,
        youngs_modulus_pa=85000.0, poissons_ratio=0.38,
        static_friction=2.20, dynamic_friction=1.85, elasticity_damping=0.10,
        bag_kind="poly_ldpe", base_rgb=(234, 236, 238), accent_rgb=(28, 32, 38),
        roughness=0.34, specular_tint=0.25, wrinkle_amp_m=0.0028,
        label_style="waybill_h", carrier_tag="SF-SOFT", routing_code="SH-104-A",
        label_scale=0.58, label_offset_uv=(0.02, -0.01), label_tilt_deg=2.2,
    ),
    PouchSpec(
        pouch_id="poly_black_m",
        display_name="炭黑电商软包 (中)",
        split="seen",
        length_m=0.190, width_m=0.122, thickness_center_m=0.052, thickness_edge_m=0.026,
        mass_kg=0.24,
        youngs_modulus_pa=92000.0, poissons_ratio=0.38,
        static_friction=2.25, dynamic_friction=1.90, elasticity_damping=0.10,
        bag_kind="poly_ldpe", base_rgb=(42, 44, 48), accent_rgb=(22, 24, 28),
        roughness=0.30, specular_tint=0.35, wrinkle_amp_m=0.0032,
        label_style="waybill_v", carrier_tag="ZTO-BAG", routing_code="HZ-208-B",
        label_scale=0.56, label_offset_uv=(-0.02, 0.01), label_tilt_deg=-2.5,
    ),
    PouchSpec(
        pouch_id="poly_blue_m",
        display_name="宝蓝物流快递袋 (中)",
        split="seen",
        length_m=0.180, width_m=0.118, thickness_center_m=0.046, thickness_edge_m=0.023,
        mass_kg=0.21,
        youngs_modulus_pa=82000.0, poissons_ratio=0.38,
        static_friction=2.20, dynamic_friction=1.85, elasticity_damping=0.10,
        bag_kind="poly_ldpe", base_rgb=(36, 114, 198), accent_rgb=(18, 68, 138),
        roughness=0.32, specular_tint=0.30, wrinkle_amp_m=0.0029,
        label_style="waybill_banner", carrier_tag="YTO-EXP", routing_code="SZ-315-C",
        label_scale=0.57, label_offset_uv=(0.01, 0.02), label_tilt_deg=1.5,
    ),
    PouchSpec(
        pouch_id="poly_yellow_s",
        display_name="亮黄加厚快递袋 (小)",
        split="seen",
        length_m=0.162, width_m=0.112, thickness_center_m=0.044, thickness_edge_m=0.022,
        mass_kg=0.19,
        youngs_modulus_pa=88000.0, poissons_ratio=0.38,
        static_friction=2.20, dynamic_friction=1.85, elasticity_damping=0.10,
        bag_kind="poly_ldpe", base_rgb=(232, 194, 34), accent_rgb=(196, 42, 34),
        roughness=0.33, specular_tint=0.28, wrinkle_amp_m=0.0026,
        label_style="waybill_compact", carrier_tag="JD-BAG", routing_code="GZ-409-D",
        label_scale=0.60, label_offset_uv=(-0.01, -0.02), label_tilt_deg=-1.8,
    ),
    PouchSpec(
        pouch_id="poly_pink_s",
        display_name="玫红时尚软包 (小)",
        split="seen",
        length_m=0.158, width_m=0.108, thickness_center_m=0.042, thickness_edge_m=0.021,
        mass_kg=0.18,
        youngs_modulus_pa=80000.0, poissons_ratio=0.38,
        static_friction=2.20, dynamic_friction=1.85, elasticity_damping=0.10,
        bag_kind="poly_ldpe", base_rgb=(224, 72, 138), accent_rgb=(156, 28, 86),
        roughness=0.35, specular_tint=0.28, wrinkle_amp_m=0.0025,
        label_style="waybill_compact", carrier_tag="STO-PK", routing_code="BJ-512-E",
        label_scale=0.60, label_offset_uv=(0.02, 0.0), label_tilt_deg=3.0,
    ),
    PouchSpec(
        pouch_id="poly_grey_l",
        display_name="银灰大号服饰袋 (大)",
        split="seen",
        length_m=0.204, width_m=0.124, thickness_center_m=0.052, thickness_edge_m=0.026,
        mass_kg=0.26,
        youngs_modulus_pa=96000.0, poissons_ratio=0.38,
        static_friction=2.25, dynamic_friction=1.90, elasticity_damping=0.11,
        bag_kind="poly_ldpe", base_rgb=(158, 166, 174), accent_rgb=(42, 46, 52),
        roughness=0.36, specular_tint=0.30, wrinkle_amp_m=0.0033,
        label_style="waybill_h", carrier_tag="EMS-BAG", routing_code="NJ-603-F",
        label_scale=0.55, label_offset_uv=(-0.03, 0.01), label_tilt_deg=-1.2,
    ),
    PouchSpec(
        pouch_id="bubble_kraft_m",
        display_name="牛皮纸气泡信封袋 (中)",
        split="seen",
        length_m=0.192, width_m=0.120, thickness_center_m=0.042, thickness_edge_m=0.021,
        mass_kg=0.20,
        youngs_modulus_pa=115000.0, poissons_ratio=0.36,
        static_friction=2.30, dynamic_friction=1.95, elasticity_damping=0.11,
        bag_kind="bubble_kraft", base_rgb=(194, 152, 98), accent_rgb=(36, 32, 28),
        roughness=0.72, specular_tint=0.08, wrinkle_amp_m=0.0018,
        label_style="waybill_h", carrier_tag="KFT-ENV", routing_code="CD-718-G",
        label_scale=0.58, label_offset_uv=(0.01, -0.01), label_tilt_deg=0.8,
    ),
    PouchSpec(
        pouch_id="bubble_white_flat",
        display_name="白色扁平气泡袋 (扁)",
        split="seen",
        length_m=0.174, width_m=0.115, thickness_center_m=0.040, thickness_edge_m=0.020,
        mass_kg=0.18,
        youngs_modulus_pa=108000.0, poissons_ratio=0.36,
        static_friction=2.25, dynamic_friction=1.90, elasticity_damping=0.10,
        bag_kind="bubble_white", base_rgb=(242, 240, 235), accent_rgb=(32, 96, 164),
        roughness=0.62, specular_tint=0.12, wrinkle_amp_m=0.0017,
        label_style="waybill_banner", carrier_tag="AIR-PAD", routing_code="WH-824-H",
        label_scale=0.58, label_offset_uv=(0.0, 0.01), label_tilt_deg=-1.0,
    ),
    PouchSpec(
        pouch_id="poly_teal_m",
        display_name="湖绿柔韧快递袋 (中)",
        split="seen",
        length_m=0.172, width_m=0.116, thickness_center_m=0.048, thickness_edge_m=0.024,
        mass_kg=0.22,
        youngs_modulus_pa=84000.0, poissons_ratio=0.38,
        static_friction=2.20, dynamic_friction=1.85, elasticity_damping=0.10,
        bag_kind="poly_ldpe", base_rgb=(44, 152, 146), accent_rgb=(18, 96, 92),
        roughness=0.34, specular_tint=0.26, wrinkle_amp_m=0.0028,
        label_style="waybill_v", carrier_tag="TEAL-EX", routing_code="XA-911-J",
        label_scale=0.58, label_offset_uv=(-0.02, -0.01), label_tilt_deg=2.0,
    ),
    PouchSpec(
        pouch_id="poly_white_plump",
        display_name="白色厚鼓服饰软袋 (厚)",
        split="seen",
        length_m=0.168, width_m=0.118, thickness_center_m=0.056, thickness_edge_m=0.028,
        mass_kg=0.25,
        youngs_modulus_pa=80000.0, poissons_ratio=0.39,
        static_friction=2.25, dynamic_friction=1.90, elasticity_damping=0.11,
        bag_kind="poly_ldpe", base_rgb=(228, 232, 236), accent_rgb=(184, 38, 42),
        roughness=0.33, specular_tint=0.28, wrinkle_amp_m=0.0034,
        label_style="waybill_banner", carrier_tag="PLP-BAG", routing_code="TJ-045-K",
        label_scale=0.58, label_offset_uv=(0.01, 0.01), label_tilt_deg=-2.4,
    ),
    # ---------------- 2 UNSEEN SOFT COURIER POUCHES (BLIND EVAL ONLY!) ----------------
    PouchSpec(
        pouch_id="unseen_orange_poly",
        display_name="亮橙电商软包 (泛化评估)",
        split="unseen",
        length_m=0.188, width_m=0.119, thickness_center_m=0.048, thickness_edge_m=0.024,
        mass_kg=0.23,
        youngs_modulus_pa=88000.0, poissons_ratio=0.38,
        static_friction=2.20, dynamic_friction=1.85, elasticity_damping=0.10,
        bag_kind="poly_ldpe", base_rgb=(236, 114, 42), accent_rgb=(172, 56, 18),
        roughness=0.33, specular_tint=0.28, wrinkle_amp_m=0.0029,
        label_style="waybill_banner", carrier_tag="ORG-SIM", routing_code="CS-612-U",
        label_scale=0.57, label_offset_uv=(0.02, 0.0), label_tilt_deg=1.8,
    ),
    PouchSpec(
        pouch_id="unseen_lavender_bubble",
        display_name="淡紫磨砂气泡袋 (泛化评估)",
        split="unseen",
        length_m=0.170, width_m=0.114, thickness_center_m=0.042, thickness_edge_m=0.021,
        mass_kg=0.19,
        youngs_modulus_pa=102000.0, poissons_ratio=0.37,
        static_friction=2.25, dynamic_friction=1.90, elasticity_damping=0.10,
        bag_kind="bubble_white", base_rgb=(188, 174, 214), accent_rgb=(88, 56, 138),
        roughness=0.58, specular_tint=0.14, wrinkle_amp_m=0.0020,
        label_style="waybill_h", carrier_tag="LAV-PAD", routing_code="QD-819-V",
        label_scale=0.58, label_offset_uv=(-0.01, 0.01), label_tilt_deg=-1.6,
    ),
)


def load_font(size: int, bold: bool = False):
    cands = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
    )
    for p in cands:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_qr_image(payload: str, target_px: int) -> Image.Image:
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=10,
        border=3,
    )
    qr.add_data(payload)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    return img.resize((target_px, target_px), Image.Resampling.NEAREST)


def draw_barcode(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, rng: np.random.Generator) -> None:
    x = x0
    while x < x1 - 4:
        w = int(rng.choice([2, 3, 4, 6]))
        gap = int(rng.choice([2, 3, 4]))
        if x + w <= x1:
            draw.rectangle([x, y0, x + w - 1, y1], fill=(18, 18, 22))
        x += w + gap


def render_bag_base_tile(spec: PouchSpec, seed: int, is_back: bool) -> Image.Image:
    """Render realistic wrinkled poly-mailer or bubble-envelope texture tile (1024x1024)."""
    rng = np.random.default_rng(seed)
    h = w = TILE_PX
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = 2.0 * (xx / (w - 1)) - 1.0  # [-1, 1]
    v = 2.0 * (yy / (h - 1)) - 1.0  # [-1, 1]

    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :, 0] = spec.base_rgb[0]
    base[:, :, 1] = spec.base_rgb[1]
    base[:, :, 2] = spec.base_rgb[2]

    # Soft pillow shading (slightly brighter at plump crown, gently darker near heat-seal margins)
    crown = np.clip((1.0 - np.abs(u) ** 2.6) * (1.0 - np.abs(v) ** 2.3), 0.0, 1.0) ** 0.55
    base *= (0.87 + 0.16 * crown)[:, :, None]

    if spec.bag_kind == "poly_ldpe":
        # Diagonal organic LDPE plastic creases & folds radiating from pinched corners/edges
        fold = np.zeros((h, w), dtype=np.float32)
        for _ in range(7):
            ang = float(rng.uniform(0.0, np.pi))
            freq = float(rng.uniform(3.5, 11.0))
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            proj = u * np.cos(ang) + v * np.sin(ang)
            env = 0.35 + 0.65 * np.clip(np.hypot(u, v) ** 1.4, 0.0, 1.0)
            fold += env * np.sin(proj * freq + ph) * float(rng.uniform(0.6, 1.3))
        fold /= 7.0
        # Subtle specular/shadow crease modulation (brighter on dark bags so creases read clearly!)
        lum = 0.299 * spec.base_rgb[0] + 0.587 * spec.base_rgb[1] + 0.114 * spec.base_rgb[2]
        gain = 26.0 if lum < 90.0 else (18.0 if lum > 200.0 else 22.0)
        base += (fold * gain)[:, :, None]

        # Pinched heat-seal perimeter flange border (~5% margin)
        edge_dist = np.minimum(1.0 - np.abs(u), 1.0 - np.abs(v))
        seam_band = np.exp(-((edge_dist - 0.045) / 0.012) ** 2)
        base -= (seam_band * (12.0 if lum > 100.0 else -14.0))[:, :, None]

        # Fine micro plastic grain
        grain = rng.normal(0.0, 2.2, (h // 4, w // 4, 1)).astype(np.float32)
        grain = cv2.resize(grain, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        base += grain
    else:
        # Kraft or white padded bubble mailer: subtle bubble dimples + paper fiber texture
        grid_f = 34.0
        dimple = (np.sin(u * np.pi * grid_f) * np.sin(v * np.pi * grid_f)) * 0.5 + 0.5
        base += ((dimple - 0.5) * (7.0 if spec.bag_kind == "bubble_white" else 9.0))[:, :, None]
        fiber = rng.normal(0.0, 5.0 if spec.bag_kind == "bubble_kraft" else 2.5, (h // 2, w // 2, 1)).astype(np.float32)
        fiber = cv2.resize(fiber, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        base += fiber
        # Crimped mailer border strip (~6% margin)
        edge_dist = np.minimum(1.0 - np.abs(u), 1.0 - np.abs(v))
        crimp = (edge_dist < 0.065).astype(np.float32) * (0.5 + 0.5 * np.sin((u + v) * 140.0))
        base -= (crimp * 10.0)[:, :, None]

    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Back face ONLY: subtle heat-seal flap seam & glue strip (NO white label, NO QR!)
    if is_back:
        seam_y = int(h * 0.24)
        lum = 0.299 * spec.base_rgb[0] + 0.587 * spec.base_rgb[1] + 0.114 * spec.base_rgb[2]
        line_c = tuple(int(np.clip(c + (18 if lum < 90 else -20), 0, 255)) for c in spec.base_rgb)
        shadow_c = tuple(int(np.clip(c + (10 if lum < 90 else -12), 0, 255)) for c in spec.base_rgb)
        draw.line([(int(w * 0.06), seam_y), (int(w * 0.94), seam_y)], fill=line_c, width=5)
        draw.line([(int(w * 0.06), seam_y + 6), (int(w * 0.94), seam_y + 6)], fill=shadow_c, width=3)
        # Subtle recycling / LDPE watermark outline near corner (small, non-label, low contrast)
        wm_c = tuple(int(np.clip(c + (14 if lum < 90 else -16), 0, 255)) for c in spec.base_rgb)
        draw.rectangle([int(w * 0.74), int(h * 0.80), int(w * 0.88), int(h * 0.88)], outline=wm_c, width=3)
        draw.text((int(w * 0.76), int(h * 0.825)), "LDPE-04", fill=wm_c, font=load_font(20, bold=True))

    return img


def paste_thermal_waybill(front_img: Image.Image, spec: PouchSpec, seed: int) -> tuple[Image.Image, str]:
    """Composite a crisp white thermal courier waybill + QR + 1D barcode onto Front (+Z) ONLY."""
    rng = np.random.default_rng(seed + 777)
    payload = f"SOFTPARCEL|{spec.pouch_id}|{spec.carrier_tag}|{spec.routing_code}|S{seed}"

    # Build white thermal shipping sticker (high contrast, realistic courier layout like reference photo!)
    if spec.label_style in ("waybill_h", "waybill_banner"):
        lw = int(TILE_PX * spec.label_scale * 1.12)
        lh = int(TILE_PX * spec.label_scale * 0.82)
    elif spec.label_style == "waybill_v":
        lw = int(TILE_PX * spec.label_scale * 0.92)
        lh = int(TILE_PX * spec.label_scale * 1.04)
    else:  # waybill_compact
        lw = int(TILE_PX * spec.label_scale * 1.02)
        lh = int(TILE_PX * spec.label_scale * 0.88)

    sticker = Image.new("RGBA", (lw, lh), (250, 250, 248, 255))
    d = ImageDraw.Draw(sticker)
    # Crisp dark border + inner divider grid (authentic Chinese/e-commerce thermal waybill!)
    d.rectangle([4, 4, lw - 5, lh - 5], outline=(28, 28, 32, 255), width=4)

    hdr_h = int(lh * 0.18)
    hdr_font_sz = max(18, min(int(hdr_h * 0.48), int(lw * 0.068)))
    if spec.label_style == "waybill_banner":
        d.rectangle([6, 6, lw - 7, hdr_h], fill=(*spec.accent_rgb, 255))
        d.text((16, int((hdr_h - hdr_font_sz) * 0.52)), f"{spec.carrier_tag}  {spec.routing_code}", fill=(255, 255, 255, 255), font=load_font(hdr_font_sz, bold=True))
    else:
        d.line([(6, hdr_h), (lw - 7, hdr_h)], fill=(28, 28, 32, 255), width=3)
        d.text((14, int((hdr_h - hdr_font_sz) * 0.52)), spec.carrier_tag, fill=(*spec.accent_rgb, 255), font=load_font(hdr_font_sz, bold=True))
        d.text((int(lw * 0.52), int((hdr_h - hdr_font_sz) * 0.52)), spec.routing_code, fill=(20, 20, 24, 255), font=load_font(int(hdr_font_sz * 0.92), bold=True))

    # Top barcode strip
    bc_y0 = hdr_h + 10
    bc_y1 = int(lh * 0.42)
    draw_barcode(d, 18, bc_y0, lw - 18, bc_y1, rng)
    d.line([(6, bc_y1 + 8), (lw - 7, bc_y1 + 8)], fill=(40, 40, 44, 255), width=3)

    # Bottom half: LARGE high-contrast scannable QR code + shipping text lines
    qr_size = int(min(lw * 0.46, (lh - bc_y1 - 24) * 0.92))
    qr_img = make_qr_image(payload, qr_size)
    qr_x = 18
    qr_y = bc_y1 + 16 + max(0, (lh - bc_y1 - 24 - qr_size) // 2)
    sticker.paste(qr_img, (qr_x, qr_y))

    tx = qr_x + qr_size + 16
    ty = bc_y1 + 20
    f_big = load_font(max(20, int(lh * 0.085)), bold=True)
    f_sm = load_font(max(15, int(lh * 0.052)), bold=False)
    d.text((tx, ty), spec.routing_code, fill=(18, 18, 22, 255), font=f_big)
    d.line([(tx, ty + int(lh * 0.11)), (lw - 16, ty + int(lh * 0.11))], fill=(90, 90, 96, 255), width=2)
    d.text((tx, ty + int(lh * 0.14)), f"ID: {spec.pouch_id[:12].upper()}", fill=(40, 40, 46, 255), font=f_sm)
    d.text((tx, ty + int(lh * 0.22)), f"WT: {spec.mass_kg:.2f} KG  SOFT", fill=(40, 40, 46, 255), font=f_sm)
    d.text((tx, ty + int(lh * 0.30)), "TO: SORT-STATION-01", fill=(40, 40, 46, 255), font=f_sm)
    # Mini secondary barcode at bottom right
    draw_barcode(d, tx, ty + int(lh * 0.39), lw - 18, min(lh - 14, ty + int(lh * 0.50)), rng)

    # Rotate sticker gently & add subtle contact shadow on the pouch surface!
    rot_sticker = sticker.rotate(spec.label_tilt_deg, resample=Image.Resampling.BICUBIC, expand=True)
    alpha = rot_sticker.split()[3]
    shadow = Image.new("RGBA", rot_sticker.size, (0, 0, 0, 0))
    shadow_mask = alpha.point(lambda p: int(p * 0.26)).filter(ImageFilter.GaussianBlur(radius=6))
    shadow.paste((15, 18, 22, 255), (0, 0), shadow_mask)

    cx = int(TILE_PX * (0.5 + spec.label_offset_uv[0]))
    cy = int(TILE_PX * (0.5 + spec.label_offset_uv[1]))
    px = cx - rot_sticker.width // 2
    py = cy - rot_sticker.height // 2

    out = front_img.convert("RGBA")
    out.alpha_composite(shadow, (px + 5, py + 6))
    out.alpha_composite(rot_sticker, (px, py))
    return out.convert("RGB"), payload


def eval_pouch_profile(
    u: np.ndarray,
    v: np.ndarray,
    spec: PouchSpec,
    rng_params: dict,
    include_wrinkles: bool = False,
    pad_xy_m: float = 0.0,
    pad_z_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate organic stuffed pillow-bag half-dimensions (x, y, half_z) for normalized u, v in [-1, 1]."""
    Lx = spec.length_m + 2.0 * pad_xy_m
    Ly = spec.width_m + 2.0 * pad_xy_m
    hz_c = 0.5 * spec.thickness_center_m + pad_z_m
    hz_e = 0.5 * spec.thickness_edge_m + pad_z_m

    # Slightly pinched waist & softly flared heat-seal corners like real poly mailers!
    x = 0.5 * Lx * u * (1.0 + 0.018 * (v ** 2))
    y = 0.5 * Ly * v * (1.0 - 0.032 * (u ** 2))

    # Full packed rectangular-cushion silhouette (matching real stuffed soft parcels in reference photo:
    # plump rounded cushion with tall soft side walls -> grips cleanly without lemon-wedge pop-out!)
    b = np.clip((1.0 - np.abs(u) ** 4.2) * (1.0 - np.abs(v) ** 4.0), 0.0, 1.0) ** 0.28

    # Gentle organic asymmetric stuffing lump (folded clothes/goods inside)
    lump = (
        0.07 * np.sin(2.4 * u + rng_params["ph1"]) * np.cos(2.1 * v + rng_params["ph2"])
        + 0.04 * np.cos(3.3 * u - 1.8 * v + rng_params["ph3"])
    )
    half_z = hz_e + (hz_c - hz_e) * b * (1.0 + lump)

    if include_wrinkles and spec.wrinkle_amp_m > 0.0:
        # Keep center sticker area flatter so thermal waybill lies cleanly on bag; stronger crinkles near perimeter!
        r_lbl = np.hypot((u - spec.label_offset_uv[0]) / 0.55, (v - spec.label_offset_uv[1]) / 0.55)
        lbl_damp = np.clip((r_lbl - 0.72) / 0.45, 0.20, 1.0)
        edge_fade = np.clip((1.0 - np.maximum(np.abs(u), np.abs(v))) / 0.07, 0.0, 1.0)
        wr = (
            0.55 * np.sin(7.5 * u + 5.2 * v + rng_params["w1"])
            + 0.45 * np.sin(6.1 * u - 8.4 * v + rng_params["w2"])
            + 0.30 * np.cos(13.0 * u + 3.0 * v + rng_params["w3"])
        )
        half_z = half_z + spec.wrinkle_amp_m * wr * lbl_damp * edge_fade

    half_z = np.maximum(half_z, hz_e * 0.75)
    return x, y, half_z


def build_tet_mesh_geometry(spec: PouchSpec, rng_params: dict, nx: int = 13, ny: int = 9, nz: int = 3) -> dict:
    """Build strictly positive-volume 5-tet Kuhn pillow tetrahedral mesh (13x9x3 = 351 nodes, 960 tets)."""
    us = np.linspace(-1.0, 1.0, nx, dtype=np.float64)
    vs = np.linspace(-1.0, 1.0, ny, dtype=np.float64)
    ws = np.linspace(-1.0, 1.0, nz, dtype=np.float64)

    UU, VV = np.meshgrid(us, vs, indexing="ij")
    # Pad sim cage by +1.5mm in XY and +2.2mm in Z so 100% of wrinkled vis_mesh sits strictly inside!
    X, Y, HZ = eval_pouch_profile(UU, VV, spec, rng_params, include_wrinkles=False, pad_xy_m=0.0015, pad_z_m=0.0022)

    pts = np.zeros((nx, ny, nz, 3), dtype=np.float64)
    for k, w_val in enumerate(ws):
        pts[:, :, k, 0] = X
        pts[:, :, k, 1] = Y
        pts[:, :, k, 2] = w_val * HZ

    def nid(i: int, j: int, k: int) -> int:
        return (i * ny + j) * nz + k

    pts_flat = pts.reshape(-1, 3)

    tets: list[tuple[int, int, int, int]] = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                v000 = nid(i, j, k)
                v100 = nid(i + 1, j, k)
                v010 = nid(i, j + 1, k)
                v110 = nid(i + 1, j + 1, k)
                v001 = nid(i, j, k + 1)
                v101 = nid(i + 1, j, k + 1)
                v011 = nid(i, j + 1, k + 1)
                v111 = nid(i + 1, j + 1, k + 1)
                if (i + j + k) % 2 == 0:
                    cell_tets = [
                        (v000, v100, v010, v001),
                        (v110, v010, v100, v111),
                        (v101, v001, v100, v111),
                        (v011, v001, v010, v111),
                        (v100, v010, v001, v111),
                    ]
                else:
                    cell_tets = [
                        (v100, v000, v110, v101),
                        (v010, v110, v000, v011),
                        (v001, v101, v000, v011),
                        (v111, v101, v110, v011),
                        (v000, v110, v101, v011),
                    ]
                for a, b, c, d in cell_tets:
                    vol6 = float(np.dot(pts_flat[b] - pts_flat[a], np.cross(pts_flat[c] - pts_flat[a], pts_flat[d] - pts_flat[a])))
                    if vol6 < 0.0:
                        c, d = d, c
                        vol6 = -vol6
                    assert vol6 > 1e-11, f"Degenerate tet in {spec.pouch_id}: vol6={vol6}"
                    tets.append((a, b, c, d))

    top_nodes = [nid(i, j, nz - 1) for i in range(nx) for j in range(ny)]
    bot_nodes = [nid(i, j, 0) for i in range(nx) for j in range(ny)]
    left_end_nodes = [nid(i, j, k) for i in range(0, 4) for j in range(ny) for k in range(nz)]
    right_end_nodes = [nid(i, j, k) for i in range(nx - 4, nx) for j in range(ny) for k in range(nz)]

    return {
        "points": pts_flat.astype(np.float32),
        "tets": np.asarray(tets, dtype=np.int32),
        "grid_shape": [nx, ny, nz],
        "top_nodes": top_nodes,
        "bot_nodes": bot_nodes,
        "left_end_nodes": left_end_nodes,
        "right_end_nodes": right_end_nodes,
    }


def build_visual_pillow_mesh(spec: PouchSpec, rng_params: dict, nu: int = 41, nv: int = 31) -> dict:
    """Build watertight high-res wrinkled pillow surface mesh with 2-sided UV atlas."""
    us = np.linspace(-1.0, 1.0, nu, dtype=np.float64)
    vs = np.linspace(-1.0, 1.0, nv, dtype=np.float64)
    UU, VV = np.meshgrid(us, vs, indexing="ij")
    X, Y, HZ_top = eval_pouch_profile(UU, VV, spec, rng_params, include_wrinkles=True)
    # Slightly different back-face wrinkle phase so front and back look organically distinct
    back_params = {k: v + 1.37 for k, v in rng_params.items()}
    _, _, HZ_bot = eval_pouch_profile(UU, VV, spec, back_params, include_wrinkles=True)

    # Pinched heat-seal seam at exact perimeter (edges meet seamlessly at z=0 with slight seam thickness)
    border = (np.abs(UU) >= 1.0 - 1e-9) | (np.abs(VV) >= 1.0 - 1e-9)
    # Top grid: indices [0 .. nu*nv - 1], bottom grid: indices [nu*nv .. 2*nu*nv - 1]
    top_pts = np.stack([X, Y, np.where(border, 0.0012, HZ_top)], axis=-1).reshape(-1, 3)
    bot_pts = np.stack([X, Y, np.where(border, -0.0012, -HZ_bot)], axis=-1).reshape(-1, 3)
    pts = np.concatenate([top_pts, bot_pts], axis=0).astype(np.float32)

    # UV atlas: [0, 0.5) = front (+Z), [0.5, 1.0) = back (-Z) with small bleed margin
    bleed = 0.004
    u_norm = 0.5 * (UU + 1.0)  # [0, 1]
    v_norm = 0.5 * (VV + 1.0)  # [0, 1]
    # Top UV: u in [bleed, 0.5 - bleed], v in [bleed, 1 - bleed]
    top_uv = np.stack([bleed + u_norm * (0.5 - 2.0 * bleed), bleed + v_norm * (1.0 - 2.0 * bleed)], axis=-1).reshape(-1, 2)
    # Back UV: mirror u so looking from -Z reads right-side-up, in [0.5 + bleed, 1 - bleed]
    bot_uv = np.stack([0.5 + bleed + (1.0 - u_norm) * (0.5 - 2.0 * bleed), bleed + v_norm * (1.0 - 2.0 * bleed)], axis=-1).reshape(-1, 2)
    uvs = np.concatenate([top_uv, bot_uv], axis=0).astype(np.float32)

    n_top = nu * nv
    tris: list[tuple[int, int, int]] = []

    def tid(i: int, j: int) -> int:
        return i * nv + j

    def bid(i: int, j: int) -> int:
        return n_top + i * nv + j

    # Top surface (+Z outward normal)
    for i in range(nu - 1):
        for j in range(nv - 1):
            a, b, c, d = tid(i, j), tid(i + 1, j), tid(i + 1, j + 1), tid(i, j + 1)
            tris.append((a, b, c))
            tris.append((a, c, d))

    # Bottom surface (-Z outward normal -> reversed winding)
    for i in range(nu - 1):
        for j in range(nv - 1):
            a, b, c, d = bid(i, j), bid(i + 1, j), bid(i + 1, j + 1), bid(i, j + 1)
            tris.append((a, c, b))
            tris.append((a, d, c))

    # Stitch perimeter heat-seal rim (4 edges) so mesh is 100% closed watertight!
    # Edge j = 0 (outward -Y)
    for i in range(nu - 1):
        tris.append((tid(i, 0), bid(i, 0), bid(i + 1, 0)))
        tris.append((tid(i, 0), bid(i + 1, 0), tid(i + 1, 0)))
    # Edge j = nv - 1 (outward +Y)
    for i in range(nu - 1):
        tris.append((tid(i, nv - 1), tid(i + 1, nv - 1), bid(i + 1, nv - 1)))
        tris.append((tid(i, nv - 1), bid(i + 1, nv - 1), bid(i, nv - 1)))
    # Edge i = 0 (outward -X)
    for j in range(nv - 1):
        tris.append((tid(0, j), tid(0, j + 1), bid(0, j + 1)))
        tris.append((tid(0, j), bid(0, j + 1), bid(0, j)))
    # Edge i = nu - 1 (outward +X)
    for j in range(nv - 1):
        tris.append((tid(nu - 1, j), bid(nu - 1, j), bid(nu - 1, j + 1)))
        tris.append((tid(nu - 1, j), bid(nu - 1, j + 1), tid(nu - 1, j + 1)))

    tris_arr = np.asarray(tris, dtype=np.int32)

    # Smooth vertex normals
    normals = np.zeros_like(pts, dtype=np.float64)
    p0 = pts[tris_arr[:, 0]].astype(np.float64)
    p1 = pts[tris_arr[:, 1]].astype(np.float64)
    p2 = pts[tris_arr[:, 2]].astype(np.float64)
    fn = np.cross(p1 - p0, p2 - p0)
    for c_idx in range(3):
        np.add.at(normals, tris_arr[:, c_idx], fn)
    nlen = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = (normals / np.maximum(nlen, 1e-12)).astype(np.float32)

    return {"points": pts, "tris": tris_arr, "uvs": uvs, "normals": normals}


def write_pouch_usd(usd_path: Path, texture_rel: str, spec: PouchSpec, tet_geo: dict, vis_geo: dict) -> dict:
    """Author clean USD asset `/Pouch` containing `sim_mesh` (TetMesh) + `vis_mesh` (Mesh)."""
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/Pouch")
    stage.SetDefaultPrim(root.GetPrim())

    # 1. Pre-tetrahedralized simulation mesh (/Pouch/sim_mesh)
    sim_mesh = UsdGeom.TetMesh.Define(stage, "/Pouch/sim_mesh")
    sim_mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(tet_geo["points"]))
    sim_mesh.CreateTetVertexIndicesAttr().Set(Vt.Vec4iArray.FromNumpy(tet_geo["tets"]))
    surf_faces = UsdGeom.TetMesh.ComputeSurfaceFaces(sim_mesh, Usd.TimeCode.Default())
    assert surf_faces is not None and len(surf_faces) > 0, f"Empty surface faces for {spec.pouch_id}"
    sim_mesh.CreateSurfaceFaceVertexIndicesAttr().Set(surf_faces)
    UsdGeom.Imageable(sim_mesh).GetPurposeAttr().Set(UsdGeom.Tokens.guide)

    # 2. High-resolution wrinkled visual mesh (/Pouch/vis_mesh)
    vis_mesh = UsdGeom.Mesh.Define(stage, "/Pouch/vis_mesh")
    vis_mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(vis_geo["points"]))
    vis_mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(vis_geo["tris"])))
    vis_mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(vis_geo["tris"].reshape(-1)))
    vis_mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(vis_geo["normals"]))
    vis_mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    vis_mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    vis_mesh.CreateDoubleSidedAttr().Set(False)

    primvars = UsdGeom.PrimvarsAPI(vis_mesh)
    st = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(vis_geo["uvs"]))

    # 3. PBR UsdPreviewSurface material (satin/glossy LDPE or matte bubble mailer!)
    mat = UsdShade.Material.Define(stage, "/Pouch/Looks/PouchMaterial")
    shader = UsdShade.Shader.Define(stage, "/Pouch/Looks/PouchMaterial/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(spec.roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.02 if spec.bag_kind == "poly_ldpe" else 0.0)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(spec.specular_tint, spec.specular_tint, spec.specular_tint)
    )
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.52 if spec.bag_kind == "poly_ldpe" else 1.35)

    st_reader = UsdShade.Shader.Define(stage, "/Pouch/Looks/PouchMaterial/PrimvarReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    st_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    tex = UsdShade.Shader.Define(stage, "/Pouch/Looks/PouchMaterial/DiffuseTexture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_rel))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
    tex_rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_rgb)

    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(vis_mesh.GetPrim()).Bind(mat)

    stage.GetRootLayer().Save()
    return {
        "sim_nodes": int(len(tet_geo["points"])),
        "sim_tets": int(len(tet_geo["tets"])),
        "sim_surface_tris": int(len(surf_faces)),
        "vis_verts": int(len(vis_geo["points"])),
        "vis_tris": int(len(vis_geo["tris"])),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.catalog.parent.mkdir(parents=True, exist_ok=True)

    qr_det = cv2.QRCodeDetector()
    catalog_pouches: dict[str, dict] = {}
    preview_tiles: list[tuple[str, Image.Image, Image.Image]] = []

    for idx, spec in enumerate(POUCH_SPECS):
        pdir = args.out_dir / spec.pouch_id
        pdir.mkdir(parents=True, exist_ok=True)
        seed = 4000 + idx * 97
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

        # Verify strict single-face QR invariant!
        dec_f, _, _ = qr_det.detectAndDecode(cv2.cvtColor(np.asarray(front_img), cv2.COLOR_RGB2BGR))
        dec_b, _, _ = qr_det.detectAndDecode(cv2.cvtColor(np.asarray(back_img), cv2.COLOR_RGB2BGR))
        assert dec_f == payload, f"{spec.pouch_id}: front QR failed to decode! got={dec_f!r} vs {payload!r}"
        assert not dec_b, f"{spec.pouch_id}: back face false QR detection {dec_b!r}!"

        # Save 2048x1024 UV atlas (flip vertically for USD V-up convention!)
        atlas = Image.new("RGB", (ATLAS_W, ATLAS_H))
        atlas.paste(front_img, (0, 0))
        atlas.paste(back_img, (TILE_PX, 0))
        atlas_path = pdir / "texture_atlas.png"
        atlas.save(atlas_path)
        front_img.save(pdir / "face_front_qr.png")
        back_img.save(pdir / "face_back_blank.png")

        # Build tetrahedral FEM mesh + high-res wrinkled visual mesh
        tet_geo = build_tet_mesh_geometry(spec, rng_params)
        vis_geo = build_visual_pillow_mesh(spec, rng_params)
        usd_path = pdir / "pouch.usdc"
        mesh_stats = write_pouch_usd(usd_path, "./texture_atlas.png", spec, tet_geo, vis_geo)

        # Save exact rest-shape simulation node metadata for fast Kabsch pose tracking at runtime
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
        catalog_pouches[spec.pouch_id] = meta
        preview_tiles.append((f"{spec.pouch_id} ({spec.split})", front_img, back_img))
        print(
            f"Built {spec.pouch_id:22s} [{spec.split:6s}] {spec.length_m*100:.1f}x{spec.width_m*100:.1f}x{spec.thickness_center_m*100:.1f}cm "
            f"E={spec.youngs_modulus_pa/1e3:.0f}kPa tets={mesh_stats['sim_tets']} vis={mesh_stats['vis_verts']}v QR=OK",
            flush=True,
        )

    # Render catalog contact sheet (12 pouches: Front + Back side-by-side in 4x3 grid!)
    cell_w, cell_h = 340, 200
    cols, rows = 4, 3
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (28, 32, 36))
    sd = ImageDraw.Draw(sheet)
    font = load_font(14, bold=True)
    for i, (title, fimg, bimg) in enumerate(preview_tiles):
        r, c = divmod(i, cols)
        x0, y0 = c * cell_w, r * cell_h
        sd.text((x0 + 8, y0 + 6), title, fill=(235, 240, 245), font=font)
        sheet.paste(fimg.resize((156, 156), Image.Resampling.LANCZOS), (x0 + 8, y0 + 32))
        sheet.paste(bimg.resize((156, 156), Image.Resampling.LANCZOS), (x0 + 174, y0 + 32))
    sheet_path = args.out_dir / "catalog_soft_pouches.png"
    sheet.save(sheet_path)

    catalog = {
        "schema_version": 1,
        "asset_type": "fem_volume_deformable_soft_pouch",
        "total_pouches": len(catalog_pouches),
        "seen_ids": [s.pouch_id for s in POUCH_SPECS if s.split == "seen"],
        "unseen_ids": [s.pouch_id for s in POUCH_SPECS if s.split == "unseen"],
        "catalog_preview_png": str(sheet_path.resolve()),
        "pouches": catalog_pouches,
    }
    args.catalog.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    print(f"\nGenerated {len(catalog_pouches)} FEM soft pouches -> {args.catalog}")
    print(f"Preview sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
