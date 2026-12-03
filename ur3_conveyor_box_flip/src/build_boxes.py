"""Procedural express-box asset generator (CPU-only, kit-less USD + PIL + qrcode).

Generates a diverse catalog of realistic courier/express parcels as self-contained
USD assets (`box.usdc` + `texture_atlas.png` + `face_qr.png` + `meta.json`).

Key guarantees:
  1. Single QR/label face invariant: ONLY local `+Z` face has the white thermal
     shipping waybill sticker + scannable QR code. All other 5 faces (`-Z`, `±X`,
     `±Y`) show cardboard grain, seam lines, packing tape, and subtle ink handling
     icons — zero white stickers or QR codes.
  2. Gripper & belt compatibility: Every box has `max(dims) <= 0.19 m` (fits cleanly
     on the 0.38 m conveyor belt), `Lz <= 0.11 m` (QR-normal thickness), and at
     least two dimensions `<= 0.118 m` (comfortably graspable by DH AG-105-145's
     0.145 m max opening with >= 2.7 cm pre-grasp clearance).
  3. Physics accuracy: Clean analytic `UsdGeom.Cube` collider + `UsdPhysics.RigidBodyAPI`
     + `UsdPhysics.MassAPI` + per-box cardboard `PhysicsMaterial`, paired with a
     separate UV-mapped 24-vertex `VisualMesh` so there is zero Z-fighting and
     rock-solid flat-face contact in Isaac Sim 6.1 PhysX.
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
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASSETS_DIR = PROJECT_ROOT / "assets" / "boxes"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "configs" / "box_catalog.json"

TILE_PX = 512
ATLAS_W = TILE_PX * 3  # 1536
ATLAS_H = TILE_PX * 2  # 1024
TILE_BLEED = 6


@dataclass(frozen=True)
class BoxSpec:
    box_id: str
    display_name: str
    split: str  # "seen" or "unseen"
    # Local dimensions (Lx, Ly, Lz) in metres. Local +Z face (size Lx x Ly) carries the ONLY QR waybill.
    size_xyz_m: tuple[float, float, float]
    mass_kg: float
    static_friction: float
    dynamic_friction: float
    restitution: float
    base_rgb: tuple[int, int, int]
    tape_rgb: tuple[int, int, int]
    tape_alpha: float
    accent_rgb: tuple[int, int, int]
    label_style: str  # "waybill_v", "waybill_h", "qr_square", "waybill_banner"
    carrier_tag: str
    routing_code: str
    roughness: float = 0.78
    corrugation_strength: float = 1.0
    label_scale: float = 0.68
    label_offset_uv: tuple[float, float] = (0.0, 0.0)


BOX_SPECS: tuple[BoxSpec, ...] = (
    BoxSpec(
        box_id="kraft_std_m",
        display_name="标准瓦楞快递箱 (中)",
        split="seen",
        size_xyz_m=(0.155, 0.112, 0.082),
        mass_kg=0.24,
        static_friction=1.05,
        dynamic_friction=0.90,
        restitution=0.02,
        base_rgb=(176, 134, 88),
        tape_rgb=(142, 102, 58),
        tape_alpha=0.55,
        accent_rgb=(28, 28, 32),
        label_style="waybill_v",
        carrier_tag="EXP-STD",
        routing_code="SH-014-A",
        label_scale=0.68,
        label_offset_uv=(0.02, -0.02),
    ),
    BoxSpec(
        box_id="kraft_cube_s",
        display_name="正方牛皮纸盒 (小)",
        split="seen",
        size_xyz_m=(0.105, 0.102, 0.095),
        mass_kg=0.20,
        static_friction=1.00,
        dynamic_friction=0.88,
        restitution=0.02,
        base_rgb=(192, 152, 104),
        tape_rgb=(175, 145, 92),
        tape_alpha=0.42,
        accent_rgb=(180, 42, 36),
        label_style="qr_square",
        carrier_tag="FAST-QR",
        routing_code="BJ-209-C",
        label_scale=0.72,
        label_offset_uv=(0.0, 0.0),
    ),
    BoxSpec(
        box_id="white_mailer_flat",
        display_name="白色扁平数码盒",
        split="seen",
        size_xyz_m=(0.165, 0.110, 0.056),
        mass_kg=0.18,
        static_friction=0.92,
        dynamic_friction=0.80,
        restitution=0.02,
        base_rgb=(228, 226, 220),
        tape_rgb=(185, 192, 198),
        tape_alpha=0.45,
        accent_rgb=(28, 92, 168),
        label_style="waybill_h",
        carrier_tag="AIR-BOX",
        routing_code="SZ-088-E",
        roughness=0.68,
        corrugation_strength=0.35,
        label_scale=0.66,
        label_offset_uv=(-0.03, 0.02),
    ),
    BoxSpec(
        box_id="yellow_parcel_m",
        display_name="鹅黄电商快递盒",
        split="seen",
        size_xyz_m=(0.145, 0.105, 0.078),
        mass_kg=0.22,
        static_friction=1.02,
        dynamic_friction=0.88,
        restitution=0.02,
        base_rgb=(214, 168, 66),
        tape_rgb=(188, 62, 48),
        tape_alpha=0.62,
        accent_rgb=(196, 36, 36),
        label_style="waybill_banner",
        carrier_tag="JD-SIM",
        routing_code="GZ-512-B",
        label_scale=0.70,
        label_offset_uv=(0.01, 0.01),
    ),
    BoxSpec(
        box_id="kraft_long_slim",
        display_name="细长瓦楞快递盒",
        split="seen",
        size_xyz_m=(0.185, 0.096, 0.072),
        mass_kg=0.23,
        static_friction=1.08,
        dynamic_friction=0.92,
        restitution=0.02,
        base_rgb=(162, 122, 80),
        tape_rgb=(112, 78, 44),
        tape_alpha=0.65,
        accent_rgb=(35, 35, 38),
        label_style="waybill_h",
        carrier_tag="LONG-EX",
        routing_code="HZ-307-D",
        label_scale=0.68,
        label_offset_uv=(0.04, 0.0),
    ),
    BoxSpec(
        box_id="dark_kraft_tall",
        display_name="深棕偏高纸箱",
        split="seen",
        size_xyz_m=(0.118, 0.108, 0.106),
        mass_kg=0.28,
        static_friction=1.12,
        dynamic_friction=0.95,
        restitution=0.02,
        base_rgb=(126, 92, 60),
        tape_rgb=(42, 42, 46),
        tape_alpha=0.72,
        accent_rgb=(24, 24, 28),
        label_style="waybill_v",
        carrier_tag="HEAVY-Q",
        routing_code="CD-701-F",
        label_scale=0.70,
        label_offset_uv=(-0.02, 0.0),
    ),
    BoxSpec(
        box_id="blue_ecom_m",
        display_name="蓝灰电商包装盒",
        split="seen",
        size_xyz_m=(0.150, 0.114, 0.068),
        mass_kg=0.21,
        static_friction=0.96,
        dynamic_friction=0.84,
        restitution=0.02,
        base_rgb=(74, 108, 146),
        tape_rgb=(215, 222, 230),
        tape_alpha=0.58,
        accent_rgb=(26, 68, 126),
        label_style="waybill_banner",
        carrier_tag="BLUE-EX",
        routing_code="NJ-418-A",
        roughness=0.72,
        corrugation_strength=0.55,
        label_scale=0.66,
        label_offset_uv=(0.0, -0.02),
    ),
    BoxSpec(
        box_id="charcoal_premium",
        display_name="炭黑精品快递盒",
        split="seen",
        size_xyz_m=(0.140, 0.100, 0.064),
        mass_kg=0.25,
        static_friction=0.98,
        dynamic_friction=0.86,
        restitution=0.02,
        base_rgb=(56, 60, 66),
        tape_rgb=(92, 96, 104),
        tape_alpha=0.60,
        accent_rgb=(20, 20, 24),
        label_style="qr_square",
        carrier_tag="SF-SIM",
        routing_code="WH-902-S",
        roughness=0.66,
        corrugation_strength=0.35,
        label_scale=0.68,
        label_offset_uv=(0.02, 0.02),
    ),
    BoxSpec(
        box_id="kraft_mini_s",
        display_name="迷你瓦楞小盒",
        split="seen",
        size_xyz_m=(0.112, 0.088, 0.062),
        mass_kg=0.15,
        static_friction=1.04,
        dynamic_friction=0.90,
        restitution=0.02,
        base_rgb=(198, 164, 118),
        tape_rgb=(176, 146, 98),
        tape_alpha=0.45,
        accent_rgb=(42, 42, 46),
        label_style="qr_square",
        carrier_tag="MINI-EX",
        routing_code="XA-103-M",
        label_scale=0.74,
        label_offset_uv=(0.0, 0.0),
    ),
    BoxSpec(
        box_id="cream_boutique_m",
        display_name="米白精品纸箱",
        split="seen",
        size_xyz_m=(0.160, 0.116, 0.088),
        mass_kg=0.26,
        static_friction=1.00,
        dynamic_friction=0.86,
        restitution=0.02,
        base_rgb=(214, 198, 170),
        tape_rgb=(58, 118, 82),
        tape_alpha=0.60,
        accent_rgb=(32, 108, 66),
        label_style="waybill_v",
        carrier_tag="EMS-SIM",
        routing_code="CQ-625-G",
        roughness=0.74,
        corrugation_strength=0.65,
        label_scale=0.66,
        label_offset_uv=(-0.02, -0.01),
    ),
    BoxSpec(
        box_id="unseen_terracotta_m",
        display_name="砖红瓦楞箱 (Unseen)",
        split="unseen",
        size_xyz_m=(0.172, 0.104, 0.074),
        mass_kg=0.24,
        static_friction=1.05,
        dynamic_friction=0.90,
        restitution=0.02,
        base_rgb=(174, 98, 74),
        tape_rgb=(210, 174, 68),
        tape_alpha=0.60,
        accent_rgb=(132, 46, 28),
        label_style="waybill_banner",
        carrier_tag="ZTO-SIM",
        routing_code="TJ-814-U",
        label_scale=0.68,
        label_offset_uv=(0.01, -0.02),
    ),
    BoxSpec(
        box_id="unseen_mint_flat",
        display_name="浅绿扁平邮盒 (Unseen)",
        split="unseen",
        size_xyz_m=(0.132, 0.116, 0.058),
        mass_kg=0.19,
        static_friction=0.95,
        dynamic_friction=0.82,
        restitution=0.02,
        base_rgb=(146, 174, 152),
        tape_rgb=(74, 88, 78),
        tape_alpha=0.58,
        accent_rgb=(36, 78, 56),
        label_style="waybill_h",
        carrier_tag="YTO-SIM",
        routing_code="QD-229-V",
        roughness=0.70,
        corrugation_strength=0.45,
        label_scale=0.68,
        label_offset_uv=(0.0, 0.02),
    ),
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _make_cardboard_tile(spec: BoxSpec, rng: np.random.Generator, tile_size: int = TILE_PX) -> Image.Image:
    """Create a realistic cardboard/mailer texture tile with fiber grain, corrugation, and edge bevel."""
    h = w = tile_size
    base = np.array(spec.base_rgb, dtype=np.float32)[None, None, :]
    img = np.broadcast_to(base, (h, w, 3)).copy()

    # Fine paper fiber noise + coarser pulp blotches
    fine = rng.normal(0.0, 4.5 * (0.4 + 0.6 * spec.corrugation_strength), (h, w, 1))
    coarse_small = rng.normal(0.0, 6.0 * spec.corrugation_strength, (h // 16, w // 16, 1))
    coarse = np.asarray(
        Image.fromarray(np.clip(coarse_small[:, :, 0] + 128.0, 0, 255).astype(np.uint8)).resize(
            (w, h), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )[:, :, None] - 128.0

    # Subtle corrugated flute lines
    yy = np.linspace(0.0, 2.0 * np.pi * 42.0, h, dtype=np.float32)[:, None, None]
    flutes = np.sin(yy) * (2.6 * spec.corrugation_strength)

    # Tiny dark kraft pulp flecks
    fleck_mask = rng.random((h, w)) < (0.004 * spec.corrugation_strength)
    img = img + fine + coarse * 0.55 + flutes
    img[fleck_mask] -= 28.0

    # Subtle edge darkening so box edges read clearly in RTX lighting
    u = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    v = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    edge = np.maximum(np.abs(uu), np.abs(vv))
    vignette = np.clip((edge - 0.86) / 0.14, 0.0, 1.0)
    img *= (1.0 - 0.16 * vignette[:, :, None])

    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="RGB")


def _blend_rect(img: Image.Image, box_xyxy: tuple[int, int, int, int], rgb: tuple[int, int, int], alpha: float) -> None:
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    d.rectangle(box_xyxy, fill=(rgb[0], rgb[1], rgb[2], int(round(alpha * 255))))
    composed = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    img.paste(composed)


def _draw_seam_and_tape(img: Image.Image, spec: BoxSpec, horizontal: bool = True, with_tape: bool = True) -> None:
    w, h = img.size
    d = ImageDraw.Draw(img)
    seam_rgb = tuple(max(0, int(c * 0.58)) for c in spec.base_rgb)
    if horizontal:
        cy = h // 2
        d.line([(16, cy), (w - 16, cy)], fill=seam_rgb, width=3)
        if with_tape:
            th = int(h * 0.14)
            _blend_rect(img, (0, cy - th // 2, w, cy + th // 2), spec.tape_rgb, spec.tape_alpha)
            d = ImageDraw.Draw(img)
            d.line([(0, cy - th // 2), (w, cy - th // 2)], fill=seam_rgb, width=1)
            d.line([(0, cy + th // 2), (w, cy + th // 2)], fill=seam_rgb, width=1)
    else:
        cx = w // 2
        d.line([(cx, 16), (cx, h - 16)], fill=seam_rgb, width=3)
        if with_tape:
            tw = int(w * 0.14)
            _blend_rect(img, (cx - tw // 2, 0, cx + tw // 2, h), spec.tape_rgb, spec.tape_alpha)


def _draw_side_handling_icons(img: Image.Image, spec: BoxSpec) -> None:
    """Draw subtle monochrome cardboard shipping icons on one side face (NEVER white stickers or QR)."""
    w, h = img.size
    d = ImageDraw.Draw(img)
    # Dark muted ink slightly darker than cardboard (or light grey on charcoal box)
    luma = 0.299 * spec.base_rgb[0] + 0.587 * spec.base_rgb[1] + 0.114 * spec.base_rgb[2]
    if luma > 95:
        ink = tuple(max(18, int(c * 0.36)) for c in spec.base_rgb)
    else:
        ink = (150, 154, 160)
    # Small corner box mark in bottom-left
    x0, y0 = int(w * 0.08), int(h * 0.72)
    s = int(w * 0.11)
    # Two small "this way up" arrows
    d.rectangle([x0, y0, x0 + s, y0 + s], outline=ink, width=3)
    for ax in (x0 + s // 3, x0 + 2 * s // 3):
        d.line([(ax, y0 + int(s * 0.78)), (ax, y0 + int(s * 0.24))], fill=ink, width=3)
        d.polygon([(ax, y0 + int(s * 0.18)), (ax - 6, y0 + int(s * 0.36)), (ax + 6, y0 + int(s * 0.36))], fill=ink)
    d.line([(x0 + 8, y0 + int(s * 0.86)), (x0 + s - 8, y0 + int(s * 0.86))], fill=ink, width=3)
    # Second small icon: keep-dry umbrella outline
    x1 = x0 + s + 14
    d.rectangle([x1, y0, x1 + s, y0 + s], outline=ink, width=3)
    d.pieslice([x1 + 10, y0 + 12, x1 + s - 10, y0 + s - 10], start=180, end=360, outline=ink, width=3)
    d.line([(x1 + s // 2, y0 + s // 2), (x1 + s // 2, y0 + s - 12)], fill=ink, width=3)


def _make_qr_image(payload: str, size_px: int) -> Image.Image:
    qr = qrcode.QRCode(
        version=2,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=8,
        border=2,
    )
    qr.add_data(payload)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    return img.resize((size_px, size_px), Image.Resampling.NEAREST)


def _draw_1d_barcode(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = x0
    while x < x0 + w - 4:
        bw = int(rng.choice([2, 3, 4, 6]))
        gap = int(rng.choice([2, 3, 5]))
        if x + bw <= x0 + w:
            draw.rectangle([x, y0, x + bw - 1, y0 + h], fill=(16, 16, 18))
        x += bw + gap


def _draw_qr_waybill_face(tile: Image.Image, spec: BoxSpec, rng: np.random.Generator) -> tuple[Image.Image, str]:
    """Composite a crisp, unmistakable white express shipping label + QR code onto the +Z face ONLY."""
    img = tile.copy()
    _draw_seam_and_tape(img, spec, horizontal=True, with_tape=True)

    W, H = img.size
    payload = (
        f"BOX={spec.box_id}|TAG={spec.carrier_tag}|ROUTE={spec.routing_code}|"
        f"DIM={int(round(spec.size_xyz_m[0]*1000))}x{int(round(spec.size_xyz_m[1]*1000))}x{int(round(spec.size_xyz_m[2]*1000))}"
    )

    # Determine label dimensions proportional to style & box face aspect
    if spec.label_style == "qr_square":
        lw = int(W * spec.label_scale)
        lh = int(H * spec.label_scale)
    elif spec.label_style == "waybill_h":
        lw = int(W * min(0.82, spec.label_scale * 1.18))
        lh = int(H * (spec.label_scale * 0.90))
    else:  # waybill_v or waybill_banner
        lw = int(W * (spec.label_scale * 0.95))
        lh = int(H * min(0.84, spec.label_scale * 1.16))

    cx = int(W * (0.5 + spec.label_offset_uv[0]))
    cy = int(H * (0.5 + spec.label_offset_uv[1]))
    x0 = max(24, min(W - 24 - lw, cx - lw // 2))
    y0 = max(24, min(H - 24 - lh, cy - lh // 2))

    # Build white thermal shipping sticker on its own canvas (bright, crisp contrast)
    label = Image.new("RGB", (lw, lh), (250, 250, 248))
    d = ImageDraw.Draw(label)
    # Dark outer border so even white mailer boxes show a crisp waybill boundary!
    border_w = 5
    d.rectangle([0, 0, lw - 1, lh - 1], outline=(26, 26, 30), width=border_w)

    f_big = _load_font(max(18, int(min(lw, lh) * 0.095)))
    f_med = _load_font(max(14, int(min(lw, lh) * 0.068)))
    f_sml = _load_font(max(11, int(min(lw, lh) * 0.048)))
    bar_seed = int(hashlib.md5(spec.box_id.encode()).hexdigest()[:8], 16)

    if spec.label_style == "qr_square":
        hdr_h = int(lh * 0.17)
        d.rectangle([border_w, border_w, lw - border_w - 1, hdr_h], fill=spec.accent_rgb)
        d.text((14, max(8, (hdr_h - 24) // 2)), f"{spec.carrier_tag}  {spec.routing_code}", fill=(252, 252, 252), font=f_med)
        qr_sz = int(min(lw - 32, lh - hdr_h - 46))
        qr_img = _make_qr_image(payload, qr_sz)
        label.paste(qr_img, ((lw - qr_sz) // 2, hdr_h + 10))
        d.text((14, lh - 30), "SCAN UP / QR LABEL", fill=(30, 30, 34), font=f_sml)
    elif spec.label_style == "waybill_h":
        hdr_h = int(lh * 0.20)
        d.rectangle([border_w, border_w, lw - border_w - 1, hdr_h], fill=spec.accent_rgb)
        d.text((14, max(8, (hdr_h - 24) // 2)), f"{spec.carrier_tag}   {spec.routing_code}", fill=(252, 252, 252), font=f_big)
        qr_sz = int(min(lh - hdr_h - 24, lw * 0.52))
        qr_img = _make_qr_image(payload, qr_sz)
        qr_x = lw - qr_sz - 12
        qr_y = hdr_h + (lh - hdr_h - qr_sz) // 2
        label.paste(qr_img, (qr_x, qr_y))
        left_w = qr_x - 24
        d.line([(qr_x - 8, hdr_h), (qr_x - 8, lh - border_w)], fill=(30, 30, 34), width=3)
        d.text((14, hdr_h + 12), spec.routing_code, fill=(18, 18, 22), font=f_big)
        d.line([(12, hdr_h + 52), (qr_x - 16, hdr_h + 52)], fill=(90, 90, 96), width=2)
        _draw_1d_barcode(d, 14, hdr_h + 64, max(40, left_w), max(36, int((lh - hdr_h) * 0.34)), bar_seed)
        d.text((14, lh - 30), f"WT:{spec.mass_kg:.2f}kg  EXP", fill=(40, 40, 46), font=f_sml)
    elif spec.label_style == "waybill_banner":
        hdr_h = int(lh * 0.18)
        d.rectangle([border_w, border_w, lw - border_w - 1, hdr_h], fill=spec.accent_rgb)
        d.text((14, max(8, (hdr_h - 24) // 2)), f"{spec.carrier_tag}", fill=(255, 255, 255), font=f_big)
        d.text((lw - 130, max(10, (hdr_h - 20) // 2)), spec.routing_code, fill=(255, 240, 180), font=f_med)
        qr_sz = int(min(lw - 36, (lh - hdr_h) * 0.64))
        qr_img = _make_qr_image(payload, qr_sz)
        label.paste(qr_img, ((lw - qr_sz) // 2, hdr_h + 10))
        by = hdr_h + qr_sz + 18
        bh = max(24, lh - by - 14)
        _draw_1d_barcode(d, 18, by, lw - 36, bh, bar_seed)
    else:  # waybill_v
        hdr_h = int(lh * 0.15)
        d.line([(border_w, hdr_h), (lw - border_w, hdr_h)], fill=(24, 24, 28), width=3)
        d.text((14, 12), f"{spec.carrier_tag}  |  {spec.routing_code}", fill=(18, 18, 22), font=f_med)
        qr_sz = int(min(lw - 36, (lh - hdr_h) * 0.62))
        qr_img = _make_qr_image(payload, qr_sz)
        label.paste(qr_img, ((lw - qr_sz) // 2, hdr_h + 10))
        by = hdr_h + qr_sz + 18
        d.line([(12, by - 4), (lw - 12, by - 4)], fill=(40, 40, 44), width=2)
        bh = max(26, lh - by - 16)
        _draw_1d_barcode(d, 18, by + 4, lw - 36, bh, bar_seed)

    # Subtle drop shadow behind white sticker for realism
    _blend_rect(img, (x0 + 4, y0 + 4, x0 + lw + 4, y0 + lh + 4), (20, 18, 16), 0.25)
    img.paste(label, (x0, y0))
    return img, payload


def _verify_qr_single_face(tiles: dict[str, Image.Image], expected_payload: str) -> dict:
    """Verify QR code is machine-decodable on +Z face AND absent on all 5 other faces."""
    det = cv2.QRCodeDetector()
    qr_img = cv2.cvtColor(np.asarray(tiles["+Z"]), cv2.COLOR_RGB2BGR)
    decoded, pts, _ = det.detectAndDecode(qr_img)
    if decoded != expected_payload:
        raise RuntimeError(f"QR verification failed on +Z face: decoded={decoded!r}, expected={expected_payload!r}")
    other_detections = {}
    for face, im in tiles.items():
        if face == "+Z":
            continue
        dec, _, _ = det.detectAndDecode(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
        if dec:
            other_detections[face] = dec
    if other_detections:
        raise RuntimeError(f"Unexpected QR detected on non-+Z faces: {other_detections}")
    return {"qr_verified_plus_z": True, "decoded_payload": decoded, "other_faces_clean": True}


def _tile_uv(col: int, row: int) -> list[tuple[float, float]]:
    """Return 4 UV coordinates (bottom-left, bottom-right, top-right, top-left) in USD V-up space."""
    px0 = col * TILE_PX + TILE_BLEED
    px1 = (col + 1) * TILE_PX - TILE_BLEED
    py0 = row * TILE_PX + TILE_BLEED
    py1 = (row + 1) * TILE_PX - TILE_BLEED
    u0, u1 = px0 / ATLAS_W, px1 / ATLAS_W
    # PIL y=0 is top -> USD v=1; PIL y=ATLAS_H is bottom -> USD v=0
    v_top = 1.0 - py0 / ATLAS_H
    v_bot = 1.0 - py1 / ATLAS_H
    return [(u0, v_bot), (u1, v_bot), (u1, v_top), (u0, v_top)]


def _build_box_usd(spec: BoxSpec, out_dir: Path, texture_name: str = "texture_atlas.png") -> Path:
    """Author a clean, self-contained USD express box with analytical box collider and UV visual mesh."""
    usd_path = out_dir / "box.usdc"
    if usd_path.exists():
        usd_path.unlink()
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/ExpressBox")
    stage.SetDefaultPrim(root.GetPrim())
    root_prim = root.GetPrim()

    # Rigid body + mass properties on root prim
    UsdPhysics.RigidBodyAPI.Apply(root_prim)
    mass_api = UsdPhysics.MassAPI.Apply(root_prim)
    mass_api.CreateMassAttr(float(spec.mass_kg))
    lx, ly, lz = spec.size_xyz_m
    ixx = spec.mass_kg * (ly * ly + lz * lz) / 12.0
    iyy = spec.mass_kg * (lx * lx + lz * lz) / 12.0
    izz = spec.mass_kg * (lx * lx + ly * ly) / 12.0
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(float(ixx), float(iyy), float(izz)))

    # Physics material for realistic cardboard friction & low bounce
    pmat_prim = stage.DefinePrim("/ExpressBox/PhysicsMaterial", "Material")
    pmat = UsdPhysics.MaterialAPI.Apply(pmat_prim)
    pmat.CreateStaticFrictionAttr(float(spec.static_friction))
    pmat.CreateDynamicFrictionAttr(float(spec.dynamic_friction))
    pmat.CreateRestitutionAttr(float(spec.restitution))

    # Analytic box collider (invisible): fastest and most stable flat-face contact in PhysX
    col = UsdGeom.Cube.Define(stage, "/ExpressBox/Collider")
    col.CreateSizeAttr(1.0)
    col.AddScaleOp().Set(Gf.Vec3f(float(lx), float(ly), float(lz)))
    col.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(col.GetPrim()).Bind(
        UsdShade.Material(pmat_prim),
        bindingStrength=UsdShade.Tokens.weakerThanDescendants,
        materialPurpose="physics",
    )

    # Visual UV-mapped 6-face mesh (24 vertices, 6 quads, explicit normals and primvars:st)
    hx, hy, hz = lx / 2.0, ly / 2.0, lz / 2.0
    # Atlas layout (col, row):
    #   (0,0): +Z (QR waybill!)   (1,0): -Z (bottom flaps)   (2,0): +X
    #   (0,1): -X                 (1,1): +Y                  (2,1): -Y
    face_defs = [
        # (name, (col, row), normal, 4 verts in CCW order matching BL, BR, TR, TL of tile)
        ("+Z", (0, 0), (0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ("-Z", (1, 0), (0, 0, -1), [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)]),
        ("+X", (2, 0), (1, 0, 0), [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
        ("-X", (0, 1), (-1, 0, 0), [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)]),
        ("+Y", (1, 1), (0, 1, 0), [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)]),
        ("-Y", (2, 1), (0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
    ]
    points, normals, uvs, counts, indices = [], [], [], [], []
    for _, (col_i, row_i), nrm, quad in face_defs:
        base_idx = len(points)
        tile_uvs = _tile_uv(col_i, row_i)
        for pt, uv in zip(quad, tile_uvs, strict=True):
            points.append(Gf.Vec3f(float(pt[0]), float(pt[1]), float(pt[2])))
            normals.append(Gf.Vec3f(float(nrm[0]), float(nrm[1]), float(nrm[2])))
            uvs.append(Gf.Vec2f(float(uv[0]), float(uv[1])))
        counts.append(4)
        indices.extend([base_idx, base_idx + 1, base_idx + 2, base_idx + 3])

    mesh = UsdGeom.Mesh.Define(stage, "/ExpressBox/VisualMesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateNormalsAttr(Vt.Vec3fArray(normals))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-hx, -hy, -hz), Gf.Vec3f(hx, hy, hz)]))
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray(uvs))

    # Visual Material: UsdPreviewSurface with relative texture_atlas.png
    mat = UsdShade.Material.Define(stage, "/ExpressBox/VisualMaterial")
    pbr = UsdShade.Shader.Define(stage, "/ExpressBox/VisualMaterial/PreviewSurface")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(spec.roughness))
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    pbr.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.12, 0.12, 0.12))

    st_reader = UsdShade.Shader.Define(stage, "/ExpressBox/VisualMaterial/STReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    tex = UsdShade.Shader.Define(stage, "/ExpressBox/VisualMaterial/DiffuseTexture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"./{texture_name}"))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")

    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    stage.GetRootLayer().Save()
    return usd_path


def build_box(spec: BoxSpec, assets_dir: Path) -> dict:
    # Validate gripper & conveyor compatibility invariants
    lx, ly, lz = spec.size_xyz_m
    if max(lx, ly, lz) > 0.195:
        raise ValueError(f"{spec.box_id}: max dim {max(lx, ly, lz)} exceeds 0.195 m belt-safe bound")
    if sorted((lx, ly, lz))[1] > 0.120:
        raise ValueError(f"{spec.box_id}: second-smallest dim exceeds 0.120 m AG-105-145 safe grasp span")
    if lz > 0.115:
        raise ValueError(f"{spec.box_id}: QR-normal thickness Lz={lz} exceeds 0.115 m")

    out_dir = assets_dir / spec.box_id
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(hashlib.sha256(spec.box_id.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    # Generate 6 distinct tiles (ONLY +Z gets white waybill + QR!)
    tiles: dict[str, Image.Image] = {}
    base_z = _make_cardboard_tile(spec, rng)
    tiles["+Z"], payload = _draw_qr_waybill_face(base_z, spec, rng)

    tiles["-Z"] = _make_cardboard_tile(spec, rng)
    _draw_seam_and_tape(tiles["-Z"], spec, horizontal=True, with_tape=True)

    tiles["+X"] = _make_cardboard_tile(spec, rng)
    _draw_seam_and_tape(tiles["+X"], spec, horizontal=False, with_tape=False)
    _draw_side_handling_icons(tiles["+X"], spec)

    tiles["-X"] = _make_cardboard_tile(spec, rng)
    _draw_seam_and_tape(tiles["-X"], spec, horizontal=False, with_tape=False)

    tiles["+Y"] = _make_cardboard_tile(spec, rng)
    _draw_side_handling_icons(tiles["+Y"], spec)

    tiles["-Y"] = _make_cardboard_tile(spec, rng)

    qr_check = _verify_qr_single_face(tiles, payload)

    atlas = Image.new("RGB", (ATLAS_W, ATLAS_H), spec.base_rgb)
    layout = [("+Z", 0, 0), ("-Z", 1, 0), ("+X", 2, 0), ("-X", 0, 1), ("+Y", 1, 1), ("-Y", 2, 1)]
    for face, col_i, row_i in layout:
        atlas.paste(tiles[face], (col_i * TILE_PX, row_i * TILE_PX))

    atlas_path = out_dir / "texture_atlas.png"
    atlas.save(atlas_path)
    tiles["+Z"].save(out_dir / "face_qr.png")
    usd_path = _build_box_usd(spec, out_dir)

    meta = {
        **asdict(spec),
        "qr_face_local_normal": [0.0, 0.0, 1.0],
        "usd_path": str(usd_path.resolve()),
        "texture_atlas_path": str(atlas_path.resolve()),
        "face_qr_preview_path": str((out_dir / "face_qr.png").resolve()),
        "qr_verification": qr_check,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return meta


def build_contact_sheet(metas: list[dict], out_path: Path) -> None:
    """Create a 4x3 visual preview sheet of all 12 box QR faces."""
    cols, rows = 4, (len(metas) + 3) // 4
    cell = 280
    pad = 18
    hdr = 38
    sheet = Image.new("RGB", (cols * (cell + pad) + pad, rows * (cell + hdr + pad) + pad), (32, 36, 40))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(12)
    for idx, m in enumerate(metas):
        r, c = divmod(idx, cols)
        x = pad + c * (cell + pad)
        y = pad + r * (cell + hdr + pad)
        im = Image.open(m["face_qr_preview_path"]).resize((cell, cell), Image.Resampling.LANCZOS)
        sheet.paste(im, (x, y))
        lx, ly, lz = m["size_xyz_m"]
        line1 = f"{m['box_id']} [{m['split']}]"
        line2 = f"{lx*100:.1f}x{ly*100:.1f}x{lz*100:.1f} cm  {m['mass_kg']:.2f} kg"
        color = (160, 235, 175) if m["split"] == "seen" else (255, 200, 120)
        draw.text((x + 2, y + cell + 4), line1, fill=color, font=font)
        draw.text((x + 2, y + cell + 20), line2, fill=(210, 215, 220), font=font)
    sheet.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    ap.add_argument("--catalog-out", type=Path, default=DEFAULT_CATALOG_PATH)
    args = ap.parse_args()
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    args.catalog_out.parent.mkdir(parents=True, exist_ok=True)

    metas = [build_box(spec, args.assets_dir) for spec in BOX_SPECS]
    contact_path = args.assets_dir / "catalog_qr_faces.png"
    build_contact_sheet(metas, contact_path)

    catalog = {
        "schema_version": 1,
        "description": "Diverse express-box catalog with a single QR/waybill face (+Z local)",
        "total_boxes": len(metas),
        "seen_ids": [m["box_id"] for m in metas if m["split"] == "seen"],
        "unseen_ids": [m["box_id"] for m in metas if m["split"] == "unseen"],
        "contact_sheet": str(contact_path.resolve()),
        "boxes": {m["box_id"]: m for m in metas},
    }
    args.catalog_out.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    print(f"Built {len(metas)} express boxes -> {args.catalog_out}")
    print(f"Contact sheet -> {contact_path}")
    for m in metas:
        lx, ly, lz = m["size_xyz_m"]
        print(f"  [{m['split']:6s}] {m['box_id']:20s} {lx*100:4.1f}x{ly*100:4.1f}x{lz*100:4.1f} cm  "
              f"mass={m['mass_kg']:.2f}kg  qr_ok={m['qr_verification']['qr_verified_plus_z']}")


if __name__ == "__main__":
    main()
