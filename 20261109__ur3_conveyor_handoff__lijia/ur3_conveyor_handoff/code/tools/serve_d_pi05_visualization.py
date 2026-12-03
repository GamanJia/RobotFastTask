"""Serve the trained UR3 policy to a local Isaac Sim process."""

import argparse
from argparse import Namespace
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import sys
import traceback
import datetime
import faulthandler

from experiment_guard import check_experiment_access
check_experiment_access()


def startup_stage(stage):
    print(json.dumps({"stage": stage, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      "pid": os.getpid(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
                      "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}), flush=True)


faulthandler.enable()
startup_stage("before_openpi_import")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/policies"))
from train_d_pi05 import make_config
from openpi.policies import policy_config
from openpi.shared import normalize
startup_stage("after_openpi_import")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--experiment", default="full_s42_lr1e5_bs8")
    parser.add_argument("--experiment-dir", type=Path,
                        help="Explicit experiment metadata directory, including newer training runs")
    parser.add_argument("--model", choices=["base", "trained"], default="trained")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != os.environ.get("UR3_GPU2_UUID", "2"):
        raise ValueError("Policy inference requires physical GPU 2")
    run = (args.experiment_dir.resolve() if args.experiment_dir is not None else
           ROOT / "runs/fast_manipulation/pi05_d_clearance52/experiments" / args.experiment)
    identity = json.loads((run / "experiment.json").read_text())
    if identity["experiment"] != args.experiment:
        raise ValueError("Experiment name does not match the requested metadata directory")
    best = json.loads((run / "best_checkpoint.json").read_text())
    settings = dict(identity, workers=0, resume=False)
    for key in ["train", "validation", "assets", "base_params"]:
        settings[key] = Path(settings[key])
    cfg = make_config(Namespace(**settings))
    checkpoint = settings["base_params"].parent if args.model == "base" else best["checkpoint"]
    norm_stats = normalize.load(settings["assets"]) if args.model == "base" else None
    from checkpoint_io_limits import install_checkpoint_io_limits
    print(json.dumps({"stage": "checkpoint_io_contexts", "contexts": install_checkpoint_io_limits()}), flush=True)
    startup_stage("before_model_load")
    faulthandler.dump_traceback_later(120, repeat=False)
    policy = policy_config.create_trained_policy(cfg, checkpoint, norm_stats=norm_stats, sample_kwargs={"num_steps": 10})
    faulthandler.cancel_dump_traceback_later()
    startup_stage("after_model_load")
    if args.socket.exists():
        raise FileExistsError(args.socket)
    with Listener(str(args.socket), family="AF_UNIX", authkey=b"ur3-local-policy") as listener:
        print("POLICY_SERVER_READY", args.model, checkpoint, flush=True)
        while True:
            connection = listener.accept()
            with connection:
                while True:
                    try:
                        observation = connection.recv()
                    except EOFError:
                        break
                    if observation.get("stop_server", False):
                        return
                    try:
                        noise = observation.pop("_policy_noise", None)
                        connection.send({"actions": policy.infer(observation, noise=noise)["actions"]})
                    except Exception:
                        connection.send({"error": traceback.format_exc()})
                        raise


if __name__ == "__main__":
    main()
