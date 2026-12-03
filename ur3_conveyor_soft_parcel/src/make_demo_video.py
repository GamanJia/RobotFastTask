"""Compose 4-view quad demo video + 8-frame keyframe filmstrip for a soft-parcel episode."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("episode_dir", type=Path)
    ap.add_argument("--out-mp4", type=Path, default=None)
    ap.add_argument("--out-strip", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=8)
    args = ap.parse_args()

    ep = args.episode_dir.resolve()
    rep = json.loads((ep / "report.json").read_text())
    main_f = read_frames(ep / "main.mp4")
    wl_f = read_frames(ep / "wrist_left.mp4")
    wr_f = read_frames(ep / "wrist_right.mp4")
    ov_path = ep / "overview.mp4"
    ov_f = read_frames(ov_path) if ov_path.is_file() else main_f
    n = min(len(main_f), len(wl_f), len(wr_f), len(ov_f))

    hdr = (
        f"{ep.name} | {rep.get('pouch_id')} ({rep.get('asset_split')}) | {rep.get('stage1_decision')} | "
        f"dur={rep.get('flip_duration_s')}s | ang={rep.get('final_label_up_angle_deg')}deg | "
        f"def_max={rep.get('max_rms_deform_mm')}mm | ok={rep.get('success')}"
    )

    out_mp4 = args.out_mp4 or (ep / "quad_demo.mp4")
    out_strip = args.out_strip or (ep / "keyframes.png")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_strip.parent.mkdir(parents=True, exist_ok=True)

    W, H = 640, 360
    writer = imageio.get_writer(str(out_mp4), format="FFMPEG", fps=30, codec="libx264", quality=8, macro_block_size=16, ffmpeg_log_level="error")
    for i in range(n):
        canvas = np.full((H * 2 + 36, W * 2, 3), 24, dtype=np.uint8)
        cv2.putText(canvas, f"{hdr} | t={i/30.0:.2f}s", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 245), 1, cv2.LINE_AA)
        top_l = cv2.resize(main_f[i], (W, H))
        top_r = cv2.resize(ov_f[i], (W, H))
        bot_l = cv2.resize(wl_f[i], (W, H))
        bot_r = cv2.resize(wr_f[i], (W, H))
        for im, lb in ((top_l, "main (640x480)"), (top_r, "overview"), (bot_l, "wrist_left"), (bot_r, "wrist_right")):
            cv2.putText(im, lb, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        canvas[36 : 36 + H, :W] = top_l
        canvas[36 : 36 + H, W:] = top_r
        canvas[36 + H :, :W] = bot_l
        canvas[36 + H :, W:] = bot_r
        writer.append_data(canvas)
    writer.close()

    # 8-frame filmstrip (top row main, bottom row overview)
    k = max(2, int(args.frames))
    idxs = np.linspace(0, n - 1, k).round().astype(int)
    tw, th = 320, 240
    strip = np.full((th * 2 + 36, tw * k, 3), 24, dtype=np.uint8)
    cv2.putText(strip, hdr, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 245, 250), 2, cv2.LINE_AA)
    for j, fi in enumerate(idxs):
        m_im = cv2.resize(main_f[fi], (tw, th))
        o_im = cv2.resize(ov_f[fi], (tw, th))
        cv2.putText(m_im, f"t={fi/30.0:.1f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 235, 40), 2, cv2.LINE_AA)
        strip[36 : 36 + th, j * tw : (j + 1) * tw] = m_im
        strip[36 + th :, j * tw : (j + 1) * tw] = o_im
    imageio.imwrite(out_strip, strip)
    print(f"Created {out_mp4} and {out_strip}")


if __name__ == "__main__":
    main()
