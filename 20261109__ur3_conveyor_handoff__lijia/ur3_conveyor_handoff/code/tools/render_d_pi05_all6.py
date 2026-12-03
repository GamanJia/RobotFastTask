"""Create an overview/main-camera MP4 and measured summary for each validation episode."""

from collections import Counter
from itertools import zip_longest
import json
import os
from pathlib import Path
import subprocess
import time

import cv2
import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "runs/fast_manipulation/pi05_d_clearance52/visualization/20261112"
FFPROBE = ROOT / "env/local/bin/ffprobe"


def probe_video(path):
    probe = json.loads(subprocess.check_output([
        str(FFPROBE), "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames", "-of", "json", str(path),
    ]))["streams"][0]
    assert (probe["width"], probe["height"], probe["avg_frame_rate"]) == (1600, 592, "30/1")
    count = int(probe["nb_read_frames"])
    assert count > 0
    return count


def render_views(directory, episode, *, checkpoint_step=1500, model_kind="full"):
    name = "pi05_step1500_views.mp4" if model_kind == "full" and checkpoint_step == 1500 else f"pi05_{model_kind}_step{checkpoint_step}_views.mp4"
    target = directory / name
    if target.exists():
        return target, probe_video(target)
    temporary = target.with_name(target.stem + ".tmp.mp4")
    left = imageio.get_reader(str(directory / "overview.mp4"), format="ffmpeg")
    right = imageio.get_reader(str(directory / "main.mp4"), format="ffmpeg")
    count = 0
    try:
        with imageio.get_writer(str(temporary), fps=30, codec="libx264", quality=8,
                                macro_block_size=16, ffmpeg_log_level="error",
                                output_params=["-movflags", "+faststart"]) as writer:
            for overview, main in zip_longest(left, right):
                assert overview is not None and main is not None
                assert overview.shape == (544, 960, 3) and main.shape == (480, 640, 3)
                canvas = np.zeros((592, 1600, 3), np.uint8)
                canvas[48:592, :960] = overview
                canvas[80:560, 960:1600] = main
                title = (f"pi0.5 {model_kind} step {checkpoint_step} | CLOSED-LOOP SIMULATION | "
                         f"{episode['garment']} | seed {episode['seed']}")
                cv2.putText(canvas, title, (18, 32), cv2.FONT_HERSHEY_SIMPLEX,
                            .85, (255, 255, 255), 2, cv2.LINE_AA)
                writer.append_data(canvas)
                count += 1
    finally:
        left.close()
        right.close()
    assert probe_video(temporary) == count
    temporary.replace(target)
    return target, count


def main():
    os.environ["IMAGEIO_FFMPEG_EXE"] = str(ROOT / "env/local/bin/ffmpeg")
    episodes = json.loads((ROOT / "data/lerobot/d_clearance52_20261111_validation/meta/source_episodes.json").read_text())
    assert len(episodes) == 6
    summaries = []
    for episode in episodes:
        directory = OUTPUT / f"{episode['garment']}_s{episode['seed']}"
        deadline = time.monotonic() + 1800
        while not (directory / "body.json").exists():
            if (directory / "error.json").exists():
                raise RuntimeError(f"Simulation failed in {directory}")
            log = (OUTPUT / "recording_all6.log").read_text(errors="replace")
            if "Traceback (most recent call last)" in log or time.monotonic() > deadline:
                raise RuntimeError(f"Recording did not complete in {directory}")
            time.sleep(3)
        report = json.loads((directory / "report.json").read_text())
        assert not report["bad_start"] and report["seed"] == episode["seed"]
        policy = report["learned_policy"]
        assert policy["checkpoint_step"] == 1500 and policy["queries"] == 48
        assert policy["execute_steps_per_query"] == 5
        assert not policy["expert_controller_used"] and not policy["expert_grasp_targets_used"]
        video, count = render_views(directory, episode)
        body = json.loads((directory / "body.json").read_text())
        with np.load(directory / "gripper_clearance.npz") as clearance:
            minimum = float(clearance["clearance_m"].min())
        grasps = Counter(event["arm"] for event in report["attach_log"] if event.get("nodes", 0) >= 3)
        summaries.append({
            "episode_index": episode["episode_index"], "seed": episode["seed"],
            "garment": episode["garment"], "video": str(video), "frames": count,
            "fps": 30, "duration_s": count / 30, "checkpoint_step": 1500,
            "body_coverage": body["body_coverage"],
            "successful_attachment_events_by_arm": {side: grasps[side] for side in ["Left", "Right"]},
            "minimum_recorded_gripper_clearance_m": minimum,
            "recorded_clearance_below_zero": minimum < 0,
            "on_belt_fraction": report["on_belt_fraction"],
            "source_environment_sha256": report["runtime_provenance"]["environment_source_sha256_at_import"],
        })
        temporary = OUTPUT / "all6_video_validation.tmp"
        temporary.write_text(json.dumps({"completed": len(summaries), "target": 6,
            "scope": "Six validation-seeded live-policy visualization episodes with stochastic cloth physics.",
            "episodes": summaries}, indent=2) + "\n")
        temporary.replace(OUTPUT / "all6_video_validation.json")
        print("VIDEO_READY", episode["seed"], count, body["body_coverage"], minimum, flush=True)
    assert len({row["seed"] for row in summaries}) == 6
    assert len({row["source_environment_sha256"] for row in summaries}) == 1
    print("ALL_SIX_VIDEOS_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
