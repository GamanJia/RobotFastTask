"""Collect corrected D short-top demonstrations with measured gripper clearance."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / "runs/fast_manipulation/e15d/11-11_clearance"
GPUS = (0, 2, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canary", action="store_true")
    parser.add_argument("--target", type=int, default=52)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("clearance_collector_base", BATCH / "collector_base_800.py")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    command = base.command

    def corrected_command(category, garment, seed):
        values, source = command(category, garment, seed)
        values[values.index("--expert") + 1] += ",h_lay=0.090,min_tcp=0.035,y_max_lay=0.38,toss_v=0.5,t_release=0.3,t_up=0.3,t_rise=0.3,q_close_wait=0.8"
        return values, source

    base.command = corrected_command
    for name in ("raw", "results", "jobs", "attempts"):
        (BATCH / name).mkdir(exist_ok=True)
    results = {p.stem: base.read(p) for p in (BATCH / "results").glob("*.json")}
    jobs = {p.stem: base.read(p) for p in (BATCH / "jobs").glob("*.json")}
    pending = [job for name, job in sorted(jobs.items()) if name not in results]
    seed = max([49999, *(job["seed"] for job in jobs.values())]) + 1
    allowed = GPUS
    next_start = {gpu: 0.0 for gpu in allowed}
    active = {}
    dispatched = 0
    with ThreadPoolExecutor(max_workers=3 if args.canary else 9) as pool:
        while True:
            for future in list(active):
                if not future.done():
                    continue
                result = future.result()
                run = BATCH / "raw" / result["run"]
                result["grade"] = "reject"
                try:
                    report = base.read(run / "report.json")
                    assert report["gripper_clearance_version"] == "d_clearance_v3"
                    with np.load(run / "gripper_clearance.npz") as z:
                        values = z["clearance_m"]
                        assert len(values) and not np.isnan(values).any()
                        minimum = float(values.min())
                    result.update(dataset_variant="D_clearance_v3", min_gripper_clearance_m=minimum)
                    if (result.get("final_phase") == "done" and (result.get("body_coverage") or 0) >= .5
                            and minimum >= .001 and result.get("label") != "sim_error"):
                        frames, keep = base.audit(run, result["done_s"])
                        result.update(grade="coarse", raw_frames=frames, training_frames=keep,
                                      instruction="flatten the garment on the conveyor")
                except (OSError, AssertionError, KeyError, ValueError, subprocess.SubprocessError) as error:
                    result["clearance_audit_error"] = repr(error)
                base.publish(BATCH / "results" / (result["run"] + ".json"), result)
                results[result["run"]] = result
                del active[future]
                print("RESULT", json.dumps(result), flush=True)

            accepted = [r for r in results.values() if r.get("grade") == "coarse"]
            active_gpu = Counter(gpu for gpu, _ in active.values())
            can_start = len(accepted) < args.target and len(active) < (3 if args.canary else 9)
            if args.canary:
                can_start = can_start and dispatched < 3
            if can_start:
                cards = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"],
                    text=True, timeout=15)
                card_rows = [tuple(map(int, line.split(","))) for line in cards.splitlines()]
                card_rows.sort(key=lambda row: (active_gpu[row[0]], row[0]))
                for gpu, used, free in card_rows:
                    if gpu not in allowed or active_gpu[gpu] >= (1 if args.canary else 3):
                        continue
                    if free < 12000 or (not active_gpu[gpu] and used > 2500) or time.monotonic() < next_start[gpu]:
                        continue
                    if pending:
                        job = pending.pop(0)
                    else:
                        garment = ("ts3", "ts_seen3")[len(jobs) % 2]
                        job = {"run": f"{garment}L4_s{seed}", "category": "Top_Short", "garment": garment, "seed": seed}
                        base.publish(BATCH / "jobs" / (job["run"] + ".json"), job)
                        jobs[job["run"]] = job
                        seed += 1
                    active[pool.submit(base.run_one, gpu, job["category"], job["garment"], job["seed"])] = gpu, job
                    next_start[gpu] = time.monotonic() + 20
                    dispatched += 1
                    print("START", gpu, job["run"], flush=True)
                    break
            finished = not active and (len(accepted) >= args.target or (args.canary and dispatched >= 3))
            base.publish(BATCH / "status.json", {
                "updated_unix": time.time(), "accepted": len(accepted), "target": args.target,
                "allowed_gpus": list(allowed), "active": dict(active_gpu), "completed": len(results),
                "min_gripper_clearance_required_m": .001, "finished": finished, "canary": args.canary,
            })
            if finished:
                print("FINISHED", len(accepted), flush=True)
                return
            time.sleep(4)


if __name__ == "__main__":
    BATCH.mkdir(parents=True, exist_ok=True)
    with (BATCH / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
