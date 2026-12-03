"""GR00T N1.7 (train_t3_groot.sh 微调出来的) 的无状态策略服务, 协议和 openpi_server.py / lehome_solution_docker_server.py
--mode stateless 一样 (POST /ping, POST /infer_chunk), fm/eval/timed_eval.py 不用改就能评它。

  - 观测: 顶视 + 左右腕部三路 480x640 RGB, 12 维关节状态 -> GR00T 的 NEW_EMBODIMENT 格式 (fm/groot/modality.json:
    video.top / left_wrist / right_wrist, state.left_arm(5) / left_gripper(1) / right_arm(5) / right_gripper(1))
  - 动作: GR00T 一次出 16 步, 四组拼回 12 维 (顺序同上); 手臂相对动作已经由 GR00T 的处理器按当前状态换回绝对值
  - 没有衣服类型预测 (garment_type_pred = None, 计时评测配 skip_warmup); 不支持衔接 (initial_actions 忽略)
  - 每块执行几个由请求的 inference_config.actions_to_execute 决定 (默认 8); next_initial_actions = 紧接着的 actions_to_keep 个
在 cgy_groot 里跑 (Isaac-GR00T 仓库根目录):
  python -I fm/policies/groot_server.py --model_path <.../groot/<exp>/checkpoint-<步数>> --port 29600 --log_jsonl .../policy_calls.jsonl
--bench libero (E13): LIBERO_PANDA 的格式 (GR00T 官方 LIBERO 例子的 modality.json): 两路 256x256 相机 (客户端已经转过 180°,
  同 GR00T 的 libero_env.py), 8 维状态 (x y z roll pitch yaw + 夹爪 2 维), 动作 7 维 (夹爪 1 = 开、0 = 合, 客户端换回环境的
  -1 / +1); 指令每次随请求的 "prompt" 字段来。fm/eval/libero_pause_eval.py --server groot 用。
--rtc (E13 第 9.6 节, 10-30): 衔接。请求里带 initial_actions (上一块还没执行的规划, k 个, 和返回的动作同一空间) 时, 用 GR00T
  N1.7 自带的推理时 RTC (gr00t_n1d7.py 的 get_action_with_features: 输入里有 action 就走 RTC; Gr00tPolicy 没把 options 往下传,
  这里自己调 model.get_action): 前缀用处理器的 apply_action 换到模型空间 (手臂按当前状态转成相对动作、再归一化); 新块的前 k 个
  位置从上一块的规划开始 (rtc_overlap_steps = k), 其中请求里 frozen_steps 个 (等待期间会执行掉的) 速度置 0 (rtc_frozen_steps),
  再往后的重叠段速度按 GR00T 的指数坡从 0 升到 1 (rtc_ramp_rate = 1), 重叠段以外照常从噪声积分。不重训, 存档和零延迟评测的是同一个。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

PROMPT = "fold the garment on the table"
BENCH = {
    "lehome": dict(emb="NEW_EMBODIMENT", state_key="observation.state", state_dim=12, img=(480, 640),
                   cams={"top": "observation.images.top_rgb", "left_wrist": "observation.images.left_rgb",
                         "right_wrist": "observation.images.right_rgb"},
                   state_parts=[("left_arm", 0, 5), ("left_gripper", 5, 6), ("right_arm", 6, 11), ("right_gripper", 11, 12)],
                   action_parts=["left_arm", "left_gripper", "right_arm", "right_gripper"]),
    "libero": dict(emb="LIBERO_PANDA", state_key="observation/state", state_dim=8, img=(256, 256),
                   cams={"image": "observation/image", "wrist_image": "observation/wrist_image"},
                   state_parts=[("x", 0, 1), ("y", 1, 2), ("z", 2, 3), ("roll", 3, 4), ("pitch", 4, 5), ("yaw", 5, 6),
                                ("gripper", 6, 8)],
                   action_parts=["x", "y", "z", "roll", "pitch", "yaw", "gripper"]),
}


def deserialize(raw: dict) -> dict:
    """和 openpi_server.py 同一格式 (图像 base64)。"""
    import base64

    out = {}
    for k, v in raw.items():
        if isinstance(v, dict) and "base64" in v:
            out[k] = np.frombuffer(base64.b64decode(v["base64"]), dtype=np.dtype(v["dtype"])).reshape(v["shape"])
        elif isinstance(v, list):
            out[k] = np.asarray(v, dtype=np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--modality_config", default=None,
                    help="NEW_EMBODIMENT 的模态配置 (fm/groot/lehome_config.py); 默认不注册, 用存档里存的那份")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=29600)
    ap.add_argument("--log_jsonl", required=True)
    ap.add_argument("--strict", action="store_true", help="GR00T 的输入 / 输出检查 (调试用, 慢一点)")
    ap.add_argument("--bench", default="lehome", choices=sorted(BENCH))
    ap.add_argument("--rtc", action="store_true", help="请求里有 initial_actions 时用 N1.7 自带的推理时 RTC 衔接 (前 k 个位置冻结成前缀)")
    args = ap.parse_args()
    B = BENCH[args.bench]

    if args.modality_config:  # 一个进程只能注册一份 NEW_EMBODIMENT 配置; 存档里已经存了, 一般不用
        import importlib.util

        spec = importlib.util.spec_from_file_location("lehome_config", os.path.abspath(args.modality_config))
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy import Gr00tPolicy

    t0 = time.time()
    policy = Gr00tPolicy(model_path=args.model_path, embodiment_tag=EmbodimentTag[B["emb"]], device="cuda:0",
                         strict=args.strict)
    mc = policy.get_modality_config()
    lang_key = mc["language"].modality_keys[0]
    horizon = len(mc["action"].delta_indices)
    log_f = open(args.log_jsonl, "a", buffering=1)

    tag = policy.embodiment_tag.value
    sap = policy.processor.state_action_processor
    act_dims = [int(sap.norm_params[tag]["action"][n]["dim"].item()) for n in B["action_parts"]]
    max_dim = int(policy.processor.max_action_dim)
    if args.rtc:
        import torch
        from gr00t.data.types import MessageType
        from gr00t.policy.gr00t_policy import _rec_to_dtype

        assert policy.model.action_head.action_dim == max_dim, (policy.model.action_head.action_dim, max_dim)

    def get_action_rtc(x: dict, state: np.ndarray, prefix: np.ndarray, frozen: int) -> dict:
        """Gr00tPolicy._get_action 同一流程, 只是把前缀 (模型空间) 作为 action 放进输入, 带上 RTC 的 options。"""
        k = len(prefix)
        vla = policy._to_vla_step_data(policy._unbatch_observation(x)[0])
        inputs = policy.collate_fn([policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": vla}])])
        inputs = _rec_to_dtype(inputs, dtype=torch.bfloat16)
        # 相对动作的归一化参数是逐步的 ((视野, D): 第 i 步的相对量分布不一样), 所以前缀先补满整个视野再归一化, 取前 k 步:
        # 新块的前 k 个位置就是前缀, 用第 0..k-1 步的参数正好对上
        full = np.concatenate([prefix, np.repeat(prefix[-1:], horizon - k, axis=0)], 0)
        parts, i = {}, 0
        for n, d in zip(B["action_parts"], act_dims):
            parts[n] = full[:, i:i + d]
            i += d
        st = {n: state[a:b][None] for n, a, b in B["state_parts"]}          # (T_state = 1, D): 相对动作的参照是当前状态
        norm = sap.apply_action(parts, tag, state=st)
        m = np.concatenate([norm[n] for n in B["action_parts"]], axis=-1)[:k]   # (k, 12 / 7)
        prev = np.zeros((1, horizon, max_dim), dtype=np.float32)
        prev[0, horizon - k:, :m.shape[1]] = m                               # RTC 取输入块的最后 k 个当重叠段
        inputs["inputs"]["action"] = torch.from_numpy(prev).to(torch.bfloat16)
        opts = {"action_horizon": horizon, "rtc_overlap_steps": k, "rtc_frozen_steps": frozen, "rtc_ramp_rate": 1.0}
        with torch.inference_mode():
            pred = policy.model.get_action(**inputs, options=opts)
        states = {n: np.stack([vla.states[n]], axis=0) for n in mc["state"].modality_keys}
        out = policy.processor.decode_action(pred["action_pred"].float().cpu().numpy(), policy.embodiment_tag, states)
        return {n: v.astype(np.float32) for n, v in out.items()}

    def infer(obs: dict, prompt: str = PROMPT, prefix=None, frozen=None) -> tuple[np.ndarray, float, int, int]:
        """返回 (动作块, 耗时 ms, 用了几个前缀动作 (重叠段), 冻结了几个)。"""
        state = np.asarray(obs[B["state_key"]], dtype=np.float32).reshape(-1)
        x = {"video": {k: np.asarray(obs[src], dtype=np.uint8)[None, None] for k, src in B["cams"].items()},
             "state": {n: state[a:b][None, None] for n, a, b in B["state_parts"]},
             "language": {lang_key: [[prompt]]}}
        t = time.perf_counter()
        k = fr = 0
        if args.rtc and prefix is not None and len(prefix) > 0:
            p = np.asarray(prefix, dtype=np.float32)[:horizon]
            k = len(p)
            fr = k if frozen is None else max(0, min(int(frozen), k))
            act = get_action_rtc(x, state, p, fr)
        else:
            act, _ = policy.get_action(x)
        a = np.concatenate([np.asarray(act[n], dtype=np.float32)[0] for n in B["action_parts"]], axis=-1)  # (16, 12 / 7)
        if fr:
            a[:fr] = p[:fr]  # 冻结的前缀原样返回 (变换来回有浮点误差)
        return a, (time.perf_counter() - t) * 1000.0, k, fr

    rng = np.random.default_rng(0)
    fake = {src: rng.integers(0, 255, B["img"] + (3,), dtype=np.uint8) for src in B["cams"].values()}
    fake[B["state_key"]] = np.zeros(B["state_dim"], dtype=np.float32)
    for _ in range(2):
        a, ms, _, _ = infer(fake)
        if args.rtc:
            _, ms_rtc, _, _ = infer(fake, prefix=a[:8], frozen=4)
    print(f"[groot_server] 加载 + 预热 {time.time() - t0:.0f}s, 动作块 {a.shape} (视野 {horizon}), 一次推理 {ms:.0f} ms, "
          + (f"衔接 (N1.7 推理时 RTC) 一次 {ms_rtc:.0f} ms, " if args.rtc else "不衔接, ")
          + f"监听 http://{args.host}:{args.port}", flush=True)
    n = [0]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            if self.path == "/ping":
                resp = {"status": "ok"}
            elif self.path == "/infer_chunk":
                a, ms, k, fr = infer(deserialize(req["obs"]), req.get("prompt") or PROMPT, req.get("initial_actions"),
                                     req.get("frozen_steps"))
                cfg = req.get("inference_config") or {}
                ate = min(int(cfg.get("actions_to_execute", 8)), len(a))
                atk = int(cfg.get("actions_to_keep", 4))
                n[0] += 1
                resp = {"actions": a[:ate].tolist(), "next_initial_actions": a[ate:ate + atk].tolist() or None,
                        "execute_in_n_steps": ate, "actions_to_keep": atk, "garment_type_pred": None,
                        "success_pred": None, "best_of_n_n_valid": None, "infer_ms": round(ms, 2), "inpaint_k": k}
                log_f.write(json.dumps({"t": time.time(), "call": n[0], "infer_ms": resp["infer_ms"], "ate": ate,
                                        "atk": atk, "k_prefix": k, "frozen": fr}) + "\n")
            else:
                self.send_error(404)
                return
            body = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    sys.exit(main())
