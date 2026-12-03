"""Collect the remaining D short tops for the user's 52-episode pilot."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time

from prepare_d_short_pilot import candidates, BODY_COVERAGE_MIN


ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / "runs/fast_manipulation/e15c/11-10_d"
OUTPUT = BATCH / "short52_fill_20261111"
GPUS = (0, 2, 3)
TARGET = 52


def main():
    sys.path.insert(0, str(BATCH))
    collector = importlib.import_module("collect_night_800")
    for name in ("raw", "results", "jobs", "attempts"):
        (OUTPUT / name).mkdir(parents=True, exist_ok=True)
    collector.RAW = OUTPUT / "raw"
    collector.RESULTS = OUTPUT / "results"
    collector.JOBS = OUTPUT / "jobs"
    collector.ATTEMPTS = OUTPUT / "attempts"
    jobs = {row["run"]: row for row in (
        json.loads(path.read_text()) for path in (OUTPUT / "jobs").glob("*.json"))}
    results = {row["run"]: row for row in (
        json.loads(path.read_text()) for path in (OUTPUT / "results").glob("*.json"))}
    pending = [job for name, job in sorted(jobs.items()) if name not in results]
    next_seed = max([39999, *(job["seed"] for job in jobs.values())]) + 1
    for garment in ("ts3", "ts_seen3"):
        collector.command("Top_Short", garment, next_seed)
    if "--check" in sys.argv:
        print(json.dumps({"allowed_gpus": GPUS, "usable_short": len(candidates(BATCH)),
                          "target": TARGET, "output": str(OUTPUT)}))
        return

    next_start = {gpu: 0.0 for gpu in GPUS}
    active = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            for future in list(active):
                if not future.done():
                    continue
                result = future.result()
                run = OUTPUT / "raw" / result["run"]
                usable = (result.get("final_phase") == "done"
                          and (result.get("body_coverage") or 0) >= BODY_COVERAGE_MIN
                          and result.get("label") != "sim_error")
                if usable:
                    try:
                        frames, keep = collector.audit(run, result["done_s"])
                        result.update(grade="coarse", raw_frames=frames, training_frames=keep,
                                      trim_after_s=result["done_s"],
                                      instruction="flatten the garment on the conveyor")
                    except (OSError, AssertionError, ValueError, subprocess.SubprocessError) as error:
                        result.update(grade="reject", label="sim_error", error=repr(error))
                collector.publish(OUTPUT / "results" / (result["run"] + ".json"), result)
                results[result["run"]] = result
                del active[future]
                print("RESULT", json.dumps(result), flush=True)

            count = len(candidates(BATCH))
            active_gpu = Counter(gpu for gpu, _ in active.values())
            if count + len(active) < TARGET and len(active) < 4:
                memory = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,memory.used,memory.free",
                     "--format=csv,noheader,nounits"], text=True, timeout=15)
                for line in memory.splitlines():
                    gpu, used, free = map(int, line.split(","))
                    if gpu not in GPUS or active_gpu[gpu] >= 2 or time.monotonic() < next_start[gpu]:
                        continue
                    if free < 12000 or (not active_gpu[gpu] and used > 2500):
                        continue
                    if pending:
                        job = pending.pop(0)
                    else:
                        garment = ("ts3", "ts_seen3")[len(jobs) % 2]
                        job = {"run": f"{garment}L4_s{next_seed}", "category": "Top_Short",
                               "garment": garment, "seed": next_seed}
                        jobs[job["run"]] = job
                        collector.publish(OUTPUT / "jobs" / (job["run"] + ".json"), job)
                        next_seed += 1
                    active[pool.submit(collector.run_episode, gpu, job)] = (gpu, job)
                    next_start[gpu] = time.monotonic() + 20
                    print("START", gpu, job["run"], flush=True)
                    break
            finished = count >= TARGET and not active
            collector.publish(OUTPUT / "status.json", {
                "target": TARGET, "usable_short": count, "allowed_gpus": list(GPUS),
                "active": {gpu: active_gpu[gpu] for gpu in GPUS},
                "finished": finished, "updated_unix": time.time(),
            })
            if finished:
                print("FINISHED", count, flush=True)
                return
            time.sleep(3)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
