"""Record all six held-out, live-policy UR3 episodes using GPUs 2 and 3."""

import argparse
import importlib.util
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
from experiment_guard import check_experiment_access
check_experiment_access()

BATCH = ROOT / "runs/fast_manipulation/e15d/11-11_clearance"
OUTPUT = ROOT / "runs/fast_manipulation/pi05_d_clearance52/visualization/20261112"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--stable-executor", action="store_true")
    parser.add_argument("--experiment", default="full_s42_lr1e5_bs8")
    parser.add_argument("--experiment-dir", type=Path,
                        help="Explicit experiment metadata directory, including newer training runs")
    parser.add_argument("--model-kind", choices=["base", "full", "action_expert"], default="full")
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--seeded-noise", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    experiment = args.experiment
    model_kind = args.model_kind
    source_dir = args.source_dir.resolve() if args.source_dir is not None else output / "_source"
    if args.source_dir is None and (model_kind != "full" or args.seeded_noise):
        raise ValueError("Model metadata and seeded action noise require a shared comparison source directory")
    experiment_dir = (args.experiment_dir.resolve() if args.experiment_dir is not None else
                      ROOT / "runs/fast_manipulation/pi05_d_clearance52/experiments" / experiment)
    identity = json.loads((experiment_dir / "experiment.json").read_text())
    if identity["experiment"] != experiment:
        raise ValueError("Experiment name does not match the requested metadata directory")
    best = json.loads((experiment_dir / "best_checkpoint.json").read_text())
    checkpoint_step = 0 if model_kind == "base" else best["step"]
    socket = Path(f"/tmp/ur3_pi05_vis_{os.getpid()}.sock")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=os.environ.get("UR3_GPU2_UUID", "2"),
               JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               OPENPI_DATA_HOME=str(ROOT / ".cache/openpi"), PYTHONNOUSERSITE="1",
               HF_LEROBOT_HOME=str(ROOT / "data/lerobot/openpi_loader_views"),
               OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "8"))
    source = BATCH / "collector_base_800.py"
    spec = importlib.util.spec_from_file_location("collection_parameters", source)
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    val = Path(os.environ.get("UR3_COMPARISON_MANIFEST", str(ROOT / "data/lerobot/d_clearance52_20261111_validation/meta/source_episodes.json")))
    episodes = json.loads(val.read_text())
    assert len(episodes) == 6 and len({episode["seed"] for episode in episodes}) == 6
    if args.seeds is not None:
        assert set(args.seeds) <= {episode["seed"] for episode in episodes}
        episodes = [episode for episode in episodes if episode["seed"] in args.seeds]
    stable_executor = args.stable_executor
    server_log = (output / "policy_server.log").open("a")
    server = subprocess.Popen([
        str(ROOT / ".venvs/pi05_train/bin/python"), "-u",
        str(ROOT / "code/tools/serve_d_pi05_visualization.py"), "--socket", str(socket),
        "--experiment", experiment, "--model", "base" if model_kind == "base" else "trained",
        "--experiment-dir", str(experiment_dir),
    ], env=env, cwd=ROOT, stdout=server_log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 240
        while not socket.exists():
            if server.poll() is not None:
                raise RuntimeError("Policy server failed. Read policy_server.log")
            if time.monotonic() > deadline:
                raise TimeoutError("Policy server initialization exceeded 240 seconds")
            time.sleep(2)
        print("POLICY_SERVER_READY", flush=True)
        summaries = []
        for episode in episodes:
            garment = episode["garment"]
            out = output / f"{garment}_s{episode['seed']}"
            report_path = out / "report.json"
            if report_path.exists():
                report = json.loads(report_path.read_text())
                assert not report["bad_start"] and report["learned_policy"]["checkpoint_step"] == checkpoint_step
                assert report["learned_policy"]["experiment"] == experiment
                assert report["learned_policy"].get("model_kind", "full") == model_kind
                if args.seeded_noise:
                    assert report["learned_policy"]["action_noise_seed"] == 20261111 + episode["seed"]
                assert report["learned_policy"]["queries"] == 48
                assert report["learned_policy"]["execute_steps_per_query"] == 5
                assert (report["learned_policy"].get("executor_version") == "gripper_hysteresis_and_clearance_v3") == stable_executor
                assert all((out / (camera + ".mp4")).stat().st_size > 0
                           for camera in ("overview", "main", "wrist_left", "wrist_right"))
                summaries.append({"directory": str(out), "garment": garment, "seed": episode["seed"],
                                  "checkpoint_step": checkpoint_step, "policy": report["learned_policy"]})
                print("REUSED", out, flush=True)
                continue
            if out.exists():
                attempts = output / "attempts"
                attempts.mkdir(exist_ok=True)
                out.rename(attempts / f"{out.name}_incomplete_{time.time_ns()}")
            out.mkdir(exist_ok=True)
            simulation_args, _ = collector.command("Top_Short", garment, episode["seed"])
            simulation_args[simulation_args.index("--expert") + 1] += ",h_lay=0.090,min_tcp=0.035,y_max_lay=0.38,toss_v=0.5,t_release=0.3,t_up=0.3,t_rise=0.3,q_close_wait=0.8"
            simulation_args[simulation_args.index("--seconds") + 1] = "10"
            simulation_args += ["--after", "2", "--policy-socket", str(socket), "--policy-duration", "8",
                     "--policy-execute-steps", "5", "--out", str(out)]
            if stable_executor:
                simulation_args.append("--stable-policy-executor")
            if args.source_dir is not None:
                simulation_args += ["--policy-experiment", experiment, "--policy-checkpoint-step", str(checkpoint_step),
                                    "--policy-model-kind", model_kind]
                if args.seeded_noise:
                    simulation_args += ["--policy-noise-seed", str(20261111 + episode["seed"])]
            snapshot = "../../../../" + str((source_dir / "e15_env.py").relative_to(ROOT))
            command = ["bash", str(ROOT / "code/scripts/e15_run.sh"), snapshot, *simulation_args]
            sim_env = dict(os.environ, GPU="3", E15_PKG=str(ROOT),
                           E15_PY=str(ROOT / ".venvs/isaac61/bin/python"), CUDA_DEVICE_ORDER="PCI_BUS_ID")
            (out / "launch.json").write_text(json.dumps({"command": command, "physical_gpu": 3,
                "policy_gpu": 2, "held_out_source_episode": episode,
                "experiment_dir": str(experiment_dir),
                "checkpoint": None if model_kind == "base" else best["checkpoint"]}, indent=2) + "\n")
            print("RECORDING", garment, episode["seed"], flush=True)
            with (out / "run.log").open("w") as log:
                subprocess.run(command, env=sim_env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=1800)
            report = json.loads((out / "report.json").read_text())
            if report["bad_start"] or report["learned_policy"]["queries"] < 2:
                raise RuntimeError(f"Episode initialization failed. Inspect {out}")
            body_env = dict(sim_env, CUDA_VISIBLE_DEVICES="")
            subprocess.run([sim_env["E15_PY"], str(collector.TOOLS / "e15b_body.py"), str(out)],
                           env=body_env, cwd=ROOT, check=True)
            summaries.append({"directory": str(out), "garment": garment, "seed": episode["seed"],
                              "checkpoint_step": checkpoint_step, "policy": report["learned_policy"]})
            temporary = output / "manifest.tmp"
            temporary.write_text(json.dumps(summaries, indent=2) + "\n")
            temporary.replace(output / "manifest.json")
            print("RECORDED", out, flush=True)
            gate_directory = os.environ.get("UR3_FIRST_CASE_GATE_DIR")
            if gate_directory and model_kind == "full" and episode["seed"] == 612001:
                gate = Path(gate_directory)
                (gate / "first_case_ready.json").write_text(json.dumps({
                    "directory": str(out), "server_pid": server.pid,
                    "recovery_id": os.environ.get("UR3_RECOVERY_ID"),
                    "queries": report["learned_policy"]["queries"],
                }, indent=2) + "\n")
                print("WAITING_FOR_FIRST_CASE_REVIEW", flush=True)
                review_deadline = time.monotonic() + 900
                while not (gate / "first_case_approved.json").exists():
                    if server.poll() is not None or time.monotonic() >= review_deadline:
                        raise RuntimeError("First-case review did not complete; stopping without retry")
                    time.sleep(2)
                approval = json.loads((gate / "first_case_approved.json").read_text())
                assert approval["recovery_id"] == os.environ["UR3_RECOVERY_ID"]
                print("FIRST_CASE_REVIEW_PASSED", flush=True)
        (output / "manifest.json").write_text(json.dumps(summaries, indent=2) + "\n")
    finally:
        if server.poll() is None and socket.exists():
            try:
                with Client(str(socket), family="AF_UNIX", authkey=b"ur3-local-policy") as connection:
                    connection.send({"stop_server": True})
                server.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                server.terminate()
                server.wait(timeout=30)
        elif server.poll() is None:
            server.terminate()
            server.wait(timeout=30)
        server_log.close()


if __name__ == "__main__":
    main()
