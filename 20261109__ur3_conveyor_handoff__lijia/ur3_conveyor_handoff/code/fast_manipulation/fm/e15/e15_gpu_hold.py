"""E15：调参期间占住自己正在用的那张卡（只占约 1 GB）。共享账号下别人的调度器会在几秒内抢走看起来空着的卡，
两次 E15 跑之间改代码的空档也会被抢（见记忆 gpu-handoff-approved）。不再迭代时关掉（tmux kill-session -t cgy_e15_keep）。
用法：CUDA_VISIBLE_DEVICES=2 python e15_gpu_hold.py --gb 1
"""
import argparse
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--gb", type=float, default=1.0)
args = ap.parse_args()
x = torch.empty(int(args.gb * 2 ** 30), dtype=torch.uint8, device="cuda")
print("holding", args.gb, "GB on", torch.cuda.get_device_name(0), flush=True)
while True:
    time.sleep(60)
