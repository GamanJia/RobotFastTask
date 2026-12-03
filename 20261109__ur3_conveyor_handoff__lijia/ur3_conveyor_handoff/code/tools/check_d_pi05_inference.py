"""Reload the trained pi0.5 checkpoint and compare held-out actions with pi05_base."""

import argparse
from argparse import Namespace
import dataclasses
import functools
import gc
import json
import os
from pathlib import Path
import sys
import time

from experiment_guard import check_experiment_access
check_experiment_access()

import numpy as np
import jax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/policies"))
from train_d_pi05 import make_config, write_json
from openpi.policies import policy_config
from openpi.shared import normalize
from openpi.training import data_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="full_s42_lr1e5_bs8")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise ValueError("Checkpoint inference uses physical GPU 2")
    run = ROOT / "runs/fast_manipulation/pi05_d_clearance52/experiments" / args.experiment
    identity = json.loads((run / "experiment.json").read_text())
    best = json.loads((run / "best_checkpoint.json").read_text())
    settings = dict(identity, workers=0, resume=False)
    for key in ["train", "validation", "assets", "base_params"]:
        settings[key] = Path(settings[key])
    cfg = make_config(Namespace(**settings))
    data_cfg = cfg.data.create(cfg.assets_dirs, cfg.model)
    validation_cfg = dataclasses.replace(data_cfg, repo_id="local/" + settings["validation"].name)
    module = data_loader._import_lerobot_dataset()
    original = module.LeRobotDataset
    module.LeRobotDataset = functools.partial(original, video_backend="pyav")
    try:
        dataset = data_loader.create_torch_dataset(validation_cfg, 50, cfg.model)
    finally:
        module.LeRobotDataset = original
    sources = json.loads((settings["validation"] / "meta/source_episodes.json").read_text())
    norm_stats = normalize.load(settings["assets"])
    predictions = {name: [] for name in ["pi05_base", "trained"]}
    expected = []
    observations = []
    noises = []
    samples = []
    offset = 0
    rng = np.random.default_rng(20261111)
    for episode in sources:
        length = episode["training_frames"]
        for index in sorted({0, length // 2, length - 1}):
            sample = dataset[offset + index]
            observation = {
                "state": np.asarray(sample["observation.state"]),
                "main": np.asarray(sample["observation.images.main"]),
                "wrist_left": np.asarray(sample["observation.images.wrist_left"]),
                "wrist_right": np.asarray(sample["observation.images.wrist_right"]),
                "prompt": str(sample["prompt"]),
            }
            noise = rng.standard_normal((50, 32)).astype(np.float32)
            expected.append(np.asarray(sample["action"]))
            observations.append(observation)
            noises.append(noise)
            samples.append({"run": episode["run"], "frame_in_episode": index, "wall_seconds": {}})
        offset += length
    for name, checkpoint, normalization in [
        ("pi05_base", settings["base_params"].parent, norm_stats),
        ("trained", best["checkpoint"], None),
    ]:
        policy = policy_config.create_trained_policy(
            cfg, checkpoint, norm_stats=normalization, sample_kwargs={"num_steps": 10})
        for observation, noise, sample_record in zip(observations, noises, samples, strict=True):
            started = time.perf_counter()
            actions = np.asarray(policy.infer(observation, noise=noise)["actions"])
            assert actions.shape == (50, 14) and np.isfinite(actions).all()
            predictions[name].append(actions)
            sample_record["wall_seconds"][name] = time.perf_counter() - started
            print("INFERENCE_SAMPLE", name, sample_record["run"], sample_record["frame_in_episode"], flush=True)
        del policy
        jax.clear_caches()
        gc.collect()
    expected = np.stack(expected)
    arm_indices = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    metrics = {}
    for name, values in predictions.items():
        actions = np.stack(values)
        difference = np.abs(actions - expected)
        metrics[name] = {
            "first_action_joint_mae_rad": float(difference[:, 0, arm_indices].mean()),
            "first_action_gripper_mae_m": float(difference[:, 0, [6, 13]].mean()),
            "chunk_joint_mae_rad": float(difference[:, :, arm_indices].mean()),
            "chunk_gripper_mae_m": float(difference[:, :, [6, 13]].mean()),
            "gripper_out_of_range_fraction": float(((actions[:, :, [6, 13]] < 0) | (actions[:, :, [6, 13]] > .145)).mean()),
        }
    result = {
        "checkpoint": best["checkpoint"], "checkpoint_step": best["step"],
        "validation_episodes": len(sources), "sampled_frames": len(samples),
        "action_shape": [50, 14], "all_actions_finite": True,
        "comparison_noise_seed": 20261111, "metrics": metrics, "samples": samples,
        "scope": "Held-out expert-observation action prediction after checkpoint reload.",
    }
    write_json(run / "inference_validation.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
