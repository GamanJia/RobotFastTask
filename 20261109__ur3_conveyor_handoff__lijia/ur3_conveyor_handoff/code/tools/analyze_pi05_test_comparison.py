"""Summarize closed-loop test components without inventing a task-success label."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def hold_intervals(events, end=8.0):
    starts = {}
    intervals = {"Left": [], "Right": []}
    for event in events:
        arm = event["arm"]
        time = min(end, max(0.0, float(event["t_s"])))
        if event["event"] == "attach" and event.get("nodes", 0) >= 3:
            starts.setdefault(arm, time)
        elif event["event"] == "detach" and arm in starts:
            intervals[arm].append((starts.pop(arm), time))
    for arm, start in starts.items():
        intervals[arm].append((start, end))
    return intervals


def analyze_episode(directory, model, seed):
    report = json.loads((directory / "report.json").read_text())
    actions = json.loads((directory / "policy_actions.json").read_text())
    assert len(actions) == 240 and report["learned_policy"]["queries"] == 48
    row = {"model": model, "seed": seed, "garment": directory.name.rsplit("_s", 1)[0]}
    joint_ids = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    for label in ("raw", "executed"):
        array = np.array([entry[label + "_action"] for entry in actions])
        assert array.shape == (240, 14) and np.isfinite(array).all()
        delta = np.diff(array, axis=0)
        second = np.diff(array[:, joint_ids], n=2, axis=0)
        row[label + "_max_joint_step_rad"] = float(np.abs(delta[:, joint_ids]).max())
        row[label + "_joint_second_difference_rms_rad"] = float(np.sqrt(np.mean(second ** 2)))
        row[label + "_max_width_step_mm"] = float(np.abs(delta[:, [6, 13]]).max() * 1000)
        query_latencies = [entry["inference_wall_s"] for entry in actions if entry["queried"]]
        row["mean_query_latency_s"] = float(np.mean(query_latencies))
        row["max_query_latency_s"] = float(max(query_latencies))
    intervals = hold_intervals(report["attach_log"])
    for arm in ("Left", "Right"):
        row[arm.lower() + "_max_hold_s"] = max((b - a for a, b in intervals[arm]), default=0)
    row["simultaneous_hold_s"] = sum(max(0, min(b, d) - max(a, c)) for a, b in intervals["Left"] for c, d in intervals["Right"])
    with np.load(directory / "joints.npz") as joints:
        times = (joints["frame_tick"] - int(joints["settle_steps"])) * float(joints["dt_s"])
        q = joints["q"][times <= 8.0 + 1e-6, :, :6]
        assert np.isfinite(q).all() and len(q) >= 239
        row["actual_joint_second_difference_rms_rad"] = float(np.sqrt(np.mean(np.diff(q, n=2, axis=0) ** 2)))
    with np.load(directory / "gripper_clearance.npz") as clearance:
        values = clearance["clearance_m"]
        # The geometry recorder uses +inf when no collider vertex projects
        # inside the conveyor footprint. It is not a failed numeric sample.
        assert not np.isnan(values).any() and not np.isneginf(values).any()
        finite = values[np.isfinite(values)]
        assert finite.size, "No finite clearance observations over the conveyor"
        row["min_actual_clearance_mm"] = float(finite.min() * 1000)
        row["outside_conveyor_projection_samples"] = int(np.isposinf(values).sum())
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    comparison = json.loads((directory / "results.json").read_text())
    assert comparison["completed_models"] == 3
    rows, initial = [], {}
    for model, result in comparison["models"].items():
        assert len(result["episodes"]) == 6
        for episode in result["episodes"]:
            folder = Path(episode["directory"])
            rows.append(analyze_episode(folder, model, episode["seed"]))
            with np.load(folder / "belt_start_state.npz") as state:
                initial[model, episode["seed"]] = state["nodal_state"][0, :, :3].copy()
    comparisons = []
    seeds = sorted(seed for model, seed in initial if model == "full")
    for seed in seeds:
        for model in ("base", "action_expert"):
            distances = np.linalg.norm(initial[model, seed] - initial["full", seed], axis=-1)
            comparisons.append({"seed": seed, "model_vs_full": model,
                                "mean_initial_vertex_distance_m": float(distances.mean()),
                                "max_initial_vertex_distance_m": float(distances.max())})
    summaries = {}
    for model in ("base", "full", "action_expert"):
        selected = [row for row in rows if row["model"] == model]
        summaries[model] = {"episodes": len(selected),
                            "episodes_with_simultaneous_grasp": sum(row["simultaneous_hold_s"] > 0 for row in selected),
                            "mean_simultaneous_hold_s": float(np.mean([row["simultaneous_hold_s"] for row in selected])),
                            "mean_actual_joint_second_difference_rms_rad": float(np.mean([row["actual_joint_second_difference_rms_rad"] for row in selected])),
                            "mean_query_latency_s": float(np.mean([row["mean_query_latency_s"] for row in selected]))}
    result = {"summaries": summaries, "episodes": rows, "initial_state_differences": comparisons,
              "definitions": {"hold_window_s": [0, 8], "attachment": "At least three attached cloth vertices; attachment alone is not successful manipulation.",
                              "motion_roughness": "RMS second difference of joint angles sampled at 30 Hz, over policy execution. Larger values indicate more abrupt motion but do not alone distinguish useful motion from jitter; an immobile failed policy may score low.",
                              "clearance": "Lowest measured gripper collider point whose XY projection is inside the conveyor footprint, relative to the belt plane; +inf denotes no projected collider vertex and is excluded from the minimum. Not a whole-robot contact-force measurement."},
              "limitations": ["Six independent seeds on Seen garments; no Unseen garment claim.",
                              "Common seeds and action noise do not guarantee identical cloth initialization.",
                              "No preregistered full-task success threshold; no aggregate success rate is claimed.",
                              "All policies use the same clearance/gripper executor; guard intervention counts must accompany clearance outcomes.",
                              "GPU sharing affects wall-clock inference latency; latency is descriptive, not an isolated speed benchmark."]}
    (directory / "detailed_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (directory / "detailed_metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summaries), flush=True)


if __name__ == "__main__":
    main()
