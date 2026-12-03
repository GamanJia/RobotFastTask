"""Run the three requested pi0.5 comparisons on six held-out procedural seeds."""

from collections import Counter
import csv
import json
import os
from pathlib import Path
import subprocess
import time

from experiment_guard import check_experiment_access
check_experiment_access()

import numpy as np

from e15b_body import cells, garment
from render_d_pi05_all6 import render_views

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "runs/fast_manipulation/pi05_d_clearance52/experiments"
OUTPUT = Path(os.environ.get("UR3_COMPARISON_OUTPUT", str(ROOT / "runs/fast_manipulation/pi05_d_clearance52/comparison_20261112")))
MODELS = [
    ("full", "full_s42_lr1e5_bs8", 3_353_433_872),
    ("base", "full_s42_lr1e5_bs8", 0),
    ("action_expert", "frozen_vlm_s42_lr1e5_bs8", 430_098_464),
]


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def collect_results(model, experiment, trainable_parameters, sources):
    rows = []
    for source in sources:
        directory = OUTPUT / model / f"{source['garment']}_s{source['seed']}"
        report = json.loads((directory / "report.json").read_text())
        policy = report["learned_policy"]
        assert policy["model_kind"] == model
        assert policy["action_noise_seed"] == 20261111 + source["seed"]
        assert policy["executor_version"] == "gripper_hysteresis_and_clearance_v3"
        assert policy["queries"] == 48 and policy["execute_steps_per_query"] == 5
        assert not policy["expert_controller_used"] and not policy["expert_grasp_targets_used"]
        video, frames = render_views(directory, source, checkpoint_step=policy["checkpoint_step"], model_kind=model)
        with np.load(directory / "belt_start_state.npz") as initial:
            positions = initial["nodal_state"][0, :, :3]
            flat, body, _ = garment(report["garment"])
            initial_coverage = cells(positions[body]) / cells(flat[body])
        with np.load(directory / "gripper_clearance.npz") as clearance:
            minimum = float(clearance["clearance_m"].min())
        grasps = Counter()
        active = set()
        for event in report["attach_log"]:
            if event.get("nodes", 0) >= 3:
                grasps[event["arm"]] += 1
                active.add(event["arm"])
            elif event["event"] == "detach":
                active.discard(event["arm"])
        guards = json.loads((directory / "policy_clearance_guard.json").read_text())
        body_result = json.loads((directory / "body.json").read_text())
        rows.append({
            "seed": source["seed"], "garment": source["garment"],
            "checkpoint_step": policy["checkpoint_step"], "video": str(video),
            "frames": frames, "duration_s": frames / 30,
            "initial_body_coverage": initial_coverage,
            "final_body_coverage": body_result["body_coverage"],
            "body_coverage_gain": body_result["body_coverage"] - initial_coverage,
            "left_grasp_events": grasps["Left"], "right_grasp_events": grasps["Right"],
            "hands_attached_at_end": sorted(active),
            "min_actual_clearance_mm": minimum * 1000,
            "actual_clearance_below_zero": minimum < 0,
            "guard_interventions": len(guards),
            "proposed_actions_below_belt_plane": sum(event["proposed_min_clearance_m"] < 0 for event in guards),
            "on_belt_fraction": report["on_belt_fraction"],
            "directory": str(directory),
            "source_sha256": report["runtime_provenance"]["environment_source_sha256_at_import"],
        })
    assert {row["seed"] for row in rows} == {source["seed"] for source in sources}
    summary = {
        "model": model, "experiment": experiment, "trainable_parameters": trainable_parameters,
        "checkpoint_step": rows[0]["checkpoint_step"], "episodes": len(rows),
        "episodes_with_any_grasp": sum(row["left_grasp_events"] + row["right_grasp_events"] > 0 for row in rows),
        "episodes_with_both_hand_grasps": sum(row["left_grasp_events"] > 0 and row["right_grasp_events"] > 0 for row in rows),
        "episodes_with_negative_actual_clearance": sum(row["actual_clearance_below_zero"] for row in rows),
        "mean_initial_body_coverage": float(np.mean([row["initial_body_coverage"] for row in rows])),
        "mean_final_body_coverage": float(np.mean([row["final_body_coverage"] for row in rows])),
        "mean_body_coverage_gain": float(np.mean([row["body_coverage_gain"] for row in rows])),
        "total_guard_interventions": sum(row["guard_interventions"] for row in rows),
        "proposed_actions_below_belt_plane": sum(row["proposed_actions_below_belt_plane"] for row in rows),
        "minimum_actual_clearance_mm": min(row["min_actual_clearance_mm"] for row in rows),
    }
    result = {"summary": summary, "episodes": rows}
    save_json(OUTPUT / model / "results.json", result)
    return result


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    os.environ["IMAGEIO_FFMPEG_EXE"] = str(ROOT / "env/local/bin/ffmpeg")
    third = EXPERIMENTS / "frozen_vlm_s42_lr1e5_bs8"
    required = ["training_complete.json", "frozen_parameter_validation_step2000.json", "inference_validation.json"]
    print("WAITING_FOR_THIRD_MODEL_VALIDATION", flush=True)
    while not all((third / name).exists() for name in required):
        log = (third / "training.log").read_text(errors="replace")
        if "Traceback (most recent call last)" in log:
            raise RuntimeError("Third-model training or inference needs recovery")
        time.sleep(5)
    assert json.loads((third / required[1]).read_text())["all_frozen_parameters_unchanged"]
    sources = json.loads(Path(os.environ.get("UR3_COMPARISON_MANIFEST", str(ROOT / "data/lerobot/d_clearance52_20261111_validation/meta/source_episodes.json"))).read_text())
    assert len(sources) == 6
    results = {}
    for model, experiment, trainable_parameters in MODELS:
        directory = OUTPUT / model
        directory.mkdir(exist_ok=True)
        command = [str(ROOT / ".venvs/isaac61/bin/python"), "-u",
                   str(ROOT / "code/tools/record_d_pi05_videos.py"),
                   "--output", str(directory), "--source-dir", str(OUTPUT / "_source"),
                   "--stable-executor", "--seeded-noise", "--model-kind", model,
                   "--experiment", experiment]
        print("COMPARISON_START", model, flush=True)
        complete = all((directory / f"{s['garment']}_s{s['seed']}" / "body.json").exists()
                       and (directory / f"{s['garment']}_s{s['seed']}" / "report.json").exists() for s in sources)
        if not complete:
            with (directory / "recording.log").open("a") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=10800)
        results[model] = collect_results(model, experiment, trainable_parameters, sources)
        save_json(OUTPUT / "results.json", {
            "completed_models": len(results), "target_models": 3,
            "scope": os.environ.get("UR3_COMPARISON_SCOPE", "Six procedural validation seeds per model, common executor and action-noise streams. Cloth physics initialization remains stochastic."),
            "models": results,
        })
        print("COMPARISON_MODEL_COMPLETE", json.dumps(results[model]["summary"]), flush=True)
    hashes = {row["source_sha256"] for result in results.values() for row in result["episodes"]}
    assert len(hashes) == 1
    rows = [result["summary"] for result in results.values()]
    with (OUTPUT / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("THREE_MODEL_COMPARISON_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
