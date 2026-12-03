"""Compose 4-view quad demo videos (main | overview / wrist_right | wrist_left)
and keyframe contact sheets for fast visual inspection of express-box flipping episodes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def find_ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    found = shutil.which("ffmpeg")
    if found:
        return found
    for cand in (
        "/data1/llj/development/ffmpeg-7.0.2-amd64-static/ffmpeg",
        "/usr/bin/ffmpeg",
    ):
        if Path(cand).is_file():
            return cand
    raise RuntimeError("ffmpeg binary not found")


def compose_quad_video(ep_dir: Path, out_mp4: Path) -> None:
    ffmpeg = find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-nostdin", "-v", "error", "-y",
        "-i", str(ep_dir / "main.mp4"),
        "-i", str(ep_dir / "overview.mp4"),
        "-i", str(ep_dir / "wrist_right.mp4"),
        "-i", str(ep_dir / "wrist_left.mp4"),
        "-filter_complex",
        "[1:v]scale=854:480[ov];"
        "[0:v][ov]hstack=inputs=2[top];"
        "[2:v]scale=320:240[wr];[3:v]scale=320:240[wl];"
        "[wr][wl]hstack=inputs=2[wrs];"
        "[wrs]pad=1494:240:0:0:color=0x202020[bot];"
        "[top][bot]vstack=inputs=2[v]",
        "-map", "[v]", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def _read_video_frames(path: Path) -> list[np.ndarray]:
    reader = imageio.get_reader(str(path))
    try:
        return [np.asarray(f, dtype=np.uint8) for f in reader]
    finally:
        reader.close()


def make_keyframe_strip(ep_dir: Path, out_png: Path, num_frames: int = 8) -> None:
    """Extract evenly spaced keyframes from main.mp4 + overview.mp4 stacked vertically."""
    frames_m = _read_video_frames(ep_dir / "main.mp4")
    frames_o = _read_video_frames(ep_dir / "overview.mp4")
    n = min(len(frames_m), len(frames_o))
    if n <= 0:
        raise RuntimeError(f"Empty video in {ep_dir}")
    indices = np.linspace(0, max(0, n - 1), num_frames, dtype=int)
    w_cell, h_m, h_o = 320, 240, 180
    hdr = 34
    canvas = Image.new("RGB", (w_cell * num_frames, hdr + h_m + h_o), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    rep = json.loads((ep_dir / "report.json").read_text()) if (ep_dir / "report.json").is_file() else {}
    title = (
        f"{ep_dir.name} | box={rep.get('box_id')} | init={rep.get('qr_init_face')} | "
        f"mode={rep.get('flip_type')}:{rep.get('handoff_mode')} | "
        f"dur={rep.get('flip_duration_s')}s | qr_angle={rep.get('final_qr_up_angle_deg')}deg | ok={rep.get('success')}"
    )
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    draw.text((8, 8), title, fill=(235, 240, 245), font=font)

    for col, fi in enumerate(indices):
        im_m = Image.fromarray(frames_m[int(fi)]).resize((w_cell, h_m), Image.Resampling.LANCZOS)
        im_o = Image.fromarray(frames_o[int(fi)]).resize((w_cell, h_o), Image.Resampling.LANCZOS)
        canvas.paste(im_m, (col * w_cell, hdr))
        canvas.paste(im_o, (col * w_cell, hdr + h_m))
        draw.text((col * w_cell + 6, hdr + 6), f"t={fi/30.0:.1f}s", fill=(255, 245, 140), font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("episode_dir", type=Path)
    ap.add_argument("--out-mp4", type=Path, default=None)
    ap.add_argument("--out-strip", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=8)
    args = ap.parse_args()
    out_mp4 = args.out_mp4 or (args.episode_dir / "quad_demo.mp4")
    out_strip = args.out_strip or (args.episode_dir / "keyframes.png")
    compose_quad_video(args.episode_dir, out_mp4)
    make_keyframe_strip(args.episode_dir, out_strip, args.frames)
    print(f"Created {out_mp4} and {out_strip}")


if __name__ == "__main__":
    main()
