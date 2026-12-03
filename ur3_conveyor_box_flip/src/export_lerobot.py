"""Export verified express-box flipping expert episodes to LeRobot v2.1 (or NumPy bundle).

Matches the exact 14D state/action + 3-camera schema of the UR3 conveyor benchmark while
ALSO writing per-frame visually-causal `subgoal_prompt` alongside the unified `task` field:
  - observation.state: float32 (14,) = [left 6 joints + left gripper width_m, right 6 joints + right gripper width_m]
  - action:            float32 (14,) = [left 6 q_cmd + left width_cmd, right 6 q_cmd + right width_cmd]
  - subgoal_prompt:    string  (1,)  = active stage-1 / stage-2 causal subgoal prompt for each frame
  - task:              unified instruction ("flip the express box on the conveyor belt so the QR code label faces upward")
  - observation.images.{main (480x640), wrist_left (240x320), wrist_right (240x320)} @ 30 fps
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

STATE_NAMES = [
    f"{side}.{n}"
    for side in ("left", "right")
    for n in ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3", "gripper_width_m")
]


def width_from_angle(a: np.ndarray) -> np.ndarray:
    """Inverse of ag_trajectory_retarget.command_width_to_angle."""
    return np.clip(0.145 - 2.0 * (0.064 * (1.0 - np.cos(a)) + 0.0582 * np.sin(a)), 0.0, 0.145)


def extract_state_action_subgoals(ep_dir: Path, n_frames: int, fallback_prompt: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with np.load(ep_dir / "joints.npz", allow_pickle=False) as z:
        q = z["q"][:n_frames]
        ft = z["frame_tick"][:n_frames]
        idx = np.searchsorted(z["cmd_tick"], ft, side="right") - 1
        names = z["joint_names"].tolist()
        main_idx = names.index("left_main_joint")
        state = np.concatenate(
            [np.concatenate([q[:, i, :6], width_from_angle(q[:, i, main_idx])[:, None]], axis=1) for i in range(2)],
            axis=1,
        ).astype(np.float32)
        action = np.concatenate(
            [np.concatenate([z["q_cmd"][idx, i, :6], z["width_cmd"][idx, i, None]], axis=1) for i in range(2)],
            axis=1,
        ).astype(np.float32)
        if "subgoal_idx" in z.files and "subgoal_vocab" in z.files:
            vocab = [str(s) for s in z["subgoal_vocab"].tolist()]
            sidx = z["subgoal_idx"][:n_frames]
            subgoals = [vocab[int(k)] for k in sidx]
        else:
            subgoals = [fallback_prompt] * n_frames
    if state.shape != (n_frames, 14) or action.shape != (n_frames, 14):
        raise ValueError(f"{ep_dir}: bad state/action shape {state.shape}/{action.shape}")
    if not (np.isfinite(state).all() and np.isfinite(action).all()):
        raise ValueError(f"{ep_dir}: non-finite values in state/action")
    return state, action, subgoals


def export_lerobot(
    manifest_path: Path,
    output_dir: Path,
    repo_id: str,
    include_unseen: bool = False,
    max_episodes: int | None = None,
) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    manifest = json.loads(manifest_path.read_text())
    episodes = manifest["episodes"]
    if not include_unseen:
        episodes = [e for e in episodes if e.get("asset_split") == "seen"]
    if max_episodes is not None:
        episodes = episodes[: int(max_episodes)]
    if not episodes:
        raise ValueError("No eligible clean episodes to export")

    features = {
        "observation.state": {"dtype": "float32", "shape": (14,), "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": (14,), "names": STATE_NAMES},
        "subgoal_prompt": {"dtype": "string", "shape": (1,), "names": None},
    }
    for cam, h, w in (("main", 480, 640), ("wrist_left", 240, 320), ("wrist_right", 240, 320)):
        features[f"observation.images.{cam}"] = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}

    ds = LeRobotDataset.create(
        repo_id=repo_id,
        root=output_dir,
        fps=30,
        features=features,
        robot_type="dual_ur3_ag105",
        image_writer_threads=6,
        video_backend="pyav",
    )
    provenance = []
    for ep_i, ep in enumerate(episodes):
        ep_dir = Path(ep["run"])
        n = int(ep["training_frames"])
        state, action, subgoals = extract_state_action_subgoals(ep_dir, n, ep["instruction"])
        readers = {cam: imageio.get_reader(ep["camera_paths"][cam]) for cam in ("main", "wrist_left", "wrist_right")}
        try:
            cam_frames = {cam: [np.asarray(f, dtype=np.uint8) for f in r] for cam, r in readers.items()}
            for i in range(n):
                frame = {
                    "observation.state": state[i],
                    "action": action[i],
                    "subgoal_prompt": subgoals[i],
                }
                for cam in ("main", "wrist_left", "wrist_right"):
                    if i >= len(cam_frames[cam]):
                        raise ValueError(f"{ep_dir}/{cam}: missing frame {i}")
                    frame[f"observation.images.{cam}"] = cam_frames[cam][i]
                ds.add_frame(frame, task=ep["instruction"])
            ds.save_episode()
        finally:
            for r in readers.values():
                r.close()
        provenance.append({"episode_index": len(provenance), **ep})
        if (ep_i + 1) % 25 == 0 or ep_i == len(episodes) - 1:
            print(f"Exported {ep_i + 1}/{len(episodes)}: {ep_dir.name} ({n} frames)", flush=True)

    (output_dir / "meta" / "source_episodes.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
    ds.stop_image_writer()
    print(f"LeRobot v2.1 dataset created at {output_dir} ({len(provenance)} episodes)")


def export_npz_bundle(
    manifest_path: Path,
    output_dir: Path,
    include_unseen: bool = False,
    max_episodes: int | None = None,
) -> None:
    manifest = json.loads(manifest_path.read_text())
    episodes = manifest["episodes"]
    if not include_unseen:
        episodes = [e for e in episodes if e.get("asset_split") == "seen"]
    if max_episodes is not None:
        episodes = episodes[: int(max_episodes)]
    if not episodes:
        raise ValueError("No eligible clean episodes to export")
    output_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for idx, ep in enumerate(episodes):
        ep_dir = Path(ep["run"])
        n = int(ep["training_frames"])
        state, action, subgoals = extract_state_action_subgoals(ep_dir, n, ep["instruction"])
        out_npz = output_dir / f"episode_{idx:05d}.npz"
        np.savez_compressed(
            out_npz,
            observation_state=state,
            action=action,
            subgoal_prompt=np.array(subgoals),
            fps=np.float32(30.0),
            state_names=np.array(STATE_NAMES),
            instruction=np.array(ep["instruction"]),
            box_id=np.array(ep["box_id"]),
        )
        index.append({"episode_index": idx, "npz": str(out_npz.resolve()), **ep})
    (output_dir / "dataset_index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")
    print(f"NPZ trajectory bundle created at {output_dir} ({len(index)} episodes)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--format", choices=["lerobot", "npz"], default="lerobot")
    ap.add_argument("--repo-id", default="local/ur3_conveyor_box_flip")
    ap.add_argument("--include-unseen", action="store_true")
    ap.add_argument("--max-episodes", type=int, default=None)
    args = ap.parse_args()
    if args.format == "lerobot":
        export_lerobot(args.manifest, args.output, args.repo_id, args.include_unseen, args.max_episodes)
    else:
        export_npz_bundle(args.manifest, args.output, args.include_unseen, args.max_episodes)


if __name__ == "__main__":
    main()
