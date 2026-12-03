"""Keep the user's reserved GPU free of this D collection's processes."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--reserved-gpu", type=int, default=1)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    batch = args.batch.resolve()
    pending = {}
    while True:
        try:
            uuid = subprocess.check_output(
                ["nvidia-smi", f"--id={args.reserved_gpu}", "--query-gpu=uuid",
                 "--format=csv,noheader"], text=True, timeout=10).strip()
            apps = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                 "--format=csv,noheader"], text=True, timeout=10)
            matches = []
            for line in apps.splitlines():
                app_uuid, raw_pid = (part.strip() for part in line.split(","))
                if app_uuid != uuid:
                    continue
                pid = int(raw_pid)
                process = Path(f"/proc/{pid}")
                try:
                    if process.stat().st_uid != os.getuid():
                        continue
                    command = (process / "cmdline").read_bytes().decode(errors="replace").split("\0")
                    if "--out" not in command[:-1] or not any("e15_env" in arg for arg in command):
                        continue
                    output = Path(command[command.index("--out") + 1])
                    output = (process / "cwd" / output).resolve()
                    if not output.is_relative_to(batch):
                        continue
                    matches.append(pid)
                    sent = signal.SIGKILL if pid in pending and time.monotonic() - pending[pid] >= 2 else signal.SIGTERM
                    os.kill(pid, sent)
                    pending.setdefault(pid, time.monotonic())
                    print(json.dumps({"event": "reserved_gpu_released", "gpu": args.reserved_gpu,
                                      "pid": pid, "signal": sent.name, "time_unix": time.time()}), flush=True)
                except (FileNotFoundError, ProcessLookupError):
                    continue
            pending = {pid: started for pid, started in pending.items() if pid in matches}
            if args.once:
                print(json.dumps({"reserved_gpu": args.reserved_gpu, "D_processes_found": matches}), flush=True)
                return
            manifest = batch / "accepted800.json"
            if manifest.exists() and json.loads(manifest.read_text()).get("status", {}).get("finished"):
                return
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(json.dumps({"event": "gpu_guard_query_retry", "error": repr(error)}), flush=True)
            if args.once:
                raise
        time.sleep(5)


if __name__ == "__main__":
    main()
