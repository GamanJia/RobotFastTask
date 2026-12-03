"""Build an audited manifest for the first usable D short-top pilot episodes."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

BODY_COVERAGE_MIN = 0.50


def candidates(batch):
    rows = []
    for results_name, raw_name in (
        ("results", "raw"), ("results800", "raw800"),
        ("short52_fill_20261111/results", "short52_fill_20261111/raw"),
    ):
        for path in (batch / results_name).glob("*.json"):
            row = json.loads(path.read_text())
            if row.get("dataset_variant", "").startswith("D_clearance_") and row.get("grade") != "coarse":
                continue
            if (row.get("category") == "Top_Short"
                    and row.get("final_phase") == "done"
                    and (row.get("body_coverage") or 0) >= BODY_COVERAGE_MIN
                    and row.get("label") != "sim_error"):
                rows.append((batch / raw_name / row["run"], row))
    return sorted(rows, key=lambda item: item[1]["seed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, default=52)
    parser.add_argument("--count-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    batch = args.batch.resolve()
    available = candidates(batch)
    selected = available[:args.count]
    if args.count_only:
        print(f"D short-top candidates: {len(available)}/{args.count}")
        raise SystemExit(0 if len(selected) == args.count else 1)
    if args.output is None:
        parser.error("--output is required when building a manifest")
    if len(selected) != args.count:
        raise ValueError(f"Need {args.count} usable short tops, found {len(selected)}")

    audit_source = batch / "collector_base_800.py"
    if not audit_source.exists():
        audit_source = batch / "collect.py"
    spec = importlib.util.spec_from_file_location("d_pilot_integrity", audit_source)
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    episodes = []
    for run, row in selected:
        report = json.loads((run / "report.json").read_text())
        garment = Path(report["garment"])
        keypoints = json.loads((garment / "keypoints.json").read_text())
        source = keypoints["source"]
        assert "Top_Short_Seen_" in source, source
        assert report["final_phase"] == "done"
        assert row["body_coverage"] >= BODY_COVERAGE_MIN and row["done_s"] > 0
        params = json.loads((run / "expert_params.json").read_text())
        assert all(params.get(key) == 1 for key in (
            "q_left_toss", "q_right_repick", "q_right_realign", "q_preland_spread"))
        log = (run / "run.log").read_text(errors="replace")
        assert not any(marker in log for marker in (
            "Deformable surface contact buffer overflow", "CUDA error:", "CUDA out of memory"))
        raw_frames, training_frames = collector.audit(run, row["done_s"])
        with np.load(run / "final_cloth.npz") as cloth:
            assert np.isfinite(cloth["positions"]).all()
        variant = row.get("dataset_variant", "D")
        if variant.startswith("D_clearance_"):
            assert report["gripper_clearance_version"] == variant.lower()
            with np.load(run / "gripper_clearance.npz") as clearance:
                assert len(clearance["physics_tick"]) > 0
                assert np.all(np.diff(clearance["physics_tick"]) == 1)
                assert not np.isnan(clearance["clearance_m"]).any()
                minimum_clearance = float(clearance["clearance_m"].min())
                assert minimum_clearance >= .001
                assert abs(minimum_clearance - row["min_gripper_clearance_m"]) < 1e-8
        with np.load(run / "joints.npz") as joints:
            first_frame_time = float(
                (joints["frame_tick"][0] - int(joints["settle_steps"]))
                * float(joints["dt_s"])
            )
        episodes.append({
            "run": str(run.relative_to(root)),
            "garment": row["garment"],
            "asset_source": source,
            "asset_split": "seen",
            "seed": row["seed"],
            "done_s": row["done_s"],
            "body_coverage": row["body_coverage"],
            "raw_frames": raw_frames,
            "training_frames": training_frames,
            "trim_after_s": row["done_s"],
            "first_frame_belt_time_s": first_frame_time,
            "camera_paths": {
                camera: str((run / f"{camera}.mp4").relative_to(root))
                for camera in ("main", "wrist_left", "wrist_right")
            },
            "command_alignment": "latest cmd_tick <= frame_tick",
            "instruction": "flatten the garment on the conveyor",
            "dataset_variant": variant,
            **({"min_gripper_clearance_m": minimum_clearance} if variant.startswith("D_clearance_") else {}),
            "acceptance_grade": "coarse",
            "original_label": row["label"],
            "stall_s": row.get("stall_s"),
        })
    assert len({episode["seed"] for episode in episodes}) == len(episodes)
    manifest = {
        "batches": [str(batch.relative_to(root))],
        "errors": [],
        "episodes": episodes,
        "dataset_variant": episodes[0]["dataset_variant"],
        "acceptance_policy": {
            "body_coverage_min": BODY_COVERAGE_MIN,
            "requires_done": True,
            "timing_and_stalls": "metadata_only",
            "raw_integrity_audited_by": "D collector audit()",
        },
        "note": "User-authorized coarse screening for the initial pi0.5 training workflow.",
    }
    assert len({episode["dataset_variant"] for episode in episodes}) == 1
    if manifest["dataset_variant"].startswith("D_clearance_"):
        manifest["acceptance_policy"]["min_gripper_clearance_m"] = .001
        manifest["acceptance_policy"]["clearance_measurement"] = "Measured rigid-body collider geometry, every 90 Hz physics step"
        manifest["note"] = "Corrected D placement demonstrations. Legacy D episodes are excluded."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(args.output)
    print(f"Prepared {len(episodes)} D short-top episodes at {args.output}")


if __name__ == "__main__":
    main()
