"""我们自己的 π0.5 (openpi_lehome.py 训出来的) 的无状态策略服务, 协议和 lehome_solution_docker_server.py --mode stateless
一样 (POST /ping, POST /infer_chunk), fm/eval/timed_eval.py 不用改就能评它 (同步 / 异步 / 延迟注入)。

和第一名的策略不同:
  - 没有衣服类型预测 -> garment_type_pred 返回 None; 计时评测要配 "skip_warmup": true, 省掉预热调用
  - 衔接 (inpainting): 只有 E10 训练时 RTC 的存档 (rtc_pi05.Pi0RTC, 配置 pi05_lehome_full_rtc) 支持 —— 请求里的
    initial_actions (k 个接续动作, 机器人空间) 按训练时同一套变换 (相对动作 + 归一化) 换到模型空间, 当前缀钉住,
    模型只生成后面的; 返回的块前 k 个就是 initial_actions 本身。别的存档照旧忽略 initial_actions ("朴素异步")。
    --no_prefix 强制忽略 (E10 的"不衔接"对照)
    --inpaint_tti T (E13 第 9.6 节, 10-30): 普通存档也衔接, 推理时 inpainting (inpaint_pi0.py, 照第一名的做法): 前缀换到模型空间,
    去噪时噪声水平高于 T 的那几步把前 k 个位置钉成前缀, 之后放开。不重训, 存档和零延迟评测的是同一个
    (冒烟时接不平, 正式评测不用, 见 inpaint_pi0.py)
    --rtc_infer (E13 第 9.6 节正式用): 推理时 RTC, 和 GR00T N1.7 自带的同一个做法 (inpaint_pi0.sample_actions_rtc):
    initial_actions = 上一块还没执行的规划 (重叠段), 请求里的 frozen_steps = 其中等待期间会执行掉的个数 (冻结);
    冻结段一直等于上一块的规划, 再往后的重叠段从上一块的规划慢慢放开
  - 每块执行几个动作由请求里的 inference_config.actions_to_execute 决定 (默认 10); next_initial_actions = 紧接着的
    actions_to_keep 个规划动作, 给异步当等待期间的接续动作
在 cgy_openpi_train 里跑 (openpi 仓库根目录):
  python -I fm/policies/openpi_server.py --config pi05_lehome_lora --checkpoint_dir <.../checkpoints/pi05_lehome_lora/<exp>/<step>> \
      --port 29500 --log_jsonl .../policy_calls.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from http.server import BaseHTTPRequestHandler, HTTPServer

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.35")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import openpi_lehome  # noqa: E402  注册 LeHome 的 TrainConfig

PROMPT = "fold the garment on the table"


def deserialize(raw: dict) -> dict:
    """和官方 dummy_docker_policy/server.py::_deserialize_observation 同一格式 (图像 base64)。"""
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
    ap.add_argument("--config", default="pi05_lehome_lora")
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=29500)
    ap.add_argument("--log_jsonl", required=True)
    ap.add_argument("--num_steps", type=int, default=10, help="去噪步数")
    ap.add_argument("--no_prefix", action="store_true", help="RTC 存档也忽略 initial_actions (不衔接的对照)")
    ap.add_argument("--inpaint_tti", type=float, default=None,
                    help="普通存档用推理时 inpainting 衔接: 噪声水平高于这个值的去噪步把前缀钉住 (第一名用 0.4 / 0.5); 不给 = 不衔接")
    ap.add_argument("--rtc_infer", action="store_true",
                    help="普通存档用推理时 RTC 衔接 (inpaint_pi0.sample_actions_rtc, 和 GR00T N1.7 自带的同一个做法): initial_actions "
                         "= 上一块还没执行的规划, 请求里的 frozen_steps = 其中等待期间会执行掉的个数")
    args = ap.parse_args()

    from openpi.policies import policy_config
    from openpi.training import config as _config

    openpi_lehome.register()
    t0 = time.time()
    policy = policy_config.create_trained_policy(_config.get_config(args.config), args.checkpoint_dir,
                                                 sample_kwargs={"num_steps": args.num_steps})
    log_f = open(args.log_jsonl, "a", buffering=1)

    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.shared import nnx_utils
    import inpaint_pi0
    import rtc_pi05

    rtc = isinstance(policy._model, rtc_pi05.Pi0RTC) and not args.no_prefix
    rti = not rtc and args.rtc_infer and not args.no_prefix                    # 普通存档: 推理时 RTC (E13 正式用)
    inp = not rtc and not rti and args.inpaint_tti is not None and not args.no_prefix   # 普通存档: 推理时 inpainting (冒烟时试过)
    horizon = policy._model.action_horizon
    if rtc:
        sample_prefix = nnx_utils.module_jit(policy._model.sample_actions)
    elif rti:
        sample_prefix = nnx_utils.module_jit(types.MethodType(inpaint_pi0.sample_actions_rtc, policy._model))
    elif inp:
        sample_prefix = nnx_utils.module_jit(types.MethodType(inpaint_pi0.sample_actions_inpaint, policy._model))
    how = ("训练时 RTC" if rtc else "推理时 RTC (GR00T 的做法)" if rti else
           f"推理时 inpainting, tti = {args.inpaint_tti}" if inp else "不衔接")
    joins = rtc or rti or inp
    print(f"[openpi_server] {type(policy._model).__name__}, 衔接 (initial_actions 当前缀) = {joins} ({how})", flush=True)

    def infer(obs: dict, prefix=None, prompt=None, frozen=None) -> tuple[np.ndarray, float, int]:
        """返回 (动作块, 耗时 ms, 冻结了几个)。"""
        x = {"observation/top_rgb": obs["observation.images.top_rgb"], "observation/left_rgb": obs["observation.images.left_rgb"],
             "observation/right_rgb": obs["observation.images.right_rgb"],
             "observation/state": np.asarray(obs["observation.state"], dtype=np.float32), "prompt": prompt or PROMPT}
        t = time.perf_counter()
        if prefix is None or not joins or len(prefix) == 0:
            a = np.asarray(policy.infer(x)["actions"], dtype=np.float32)
            return a, (time.perf_counter() - t) * 1000.0, 0
        # 和 openpi Policy.infer 同一流程, 只是把前缀也过一遍输入变换 (相对动作、归一化、补到 32 维), 再钉进采样
        p = np.asarray(prefix, dtype=np.float32)[:horizon]
        k = len(p)
        x["actions"] = np.concatenate([p, np.repeat(p[-1:], horizon - k, axis=0)], 0)
        inputs = policy._input_transform(jax.tree.map(lambda v: v, x))
        act_prefix = jnp.asarray(inputs.pop("actions"))[None]
        inputs = jax.tree.map(lambda v: jnp.asarray(v)[None], inputs)
        policy._rng, r = jax.random.split(policy._rng)
        obs_m = _model.Observation.from_dict(inputs)
        if rti:   # 前 k 个都是上一块的规划 (重叠段), 其中前 fr 个冻结
            fr = k if frozen is None else max(0, min(int(frozen), k))
            out = sample_prefix(r, obs_m, num_steps=args.num_steps, action_prefix=act_prefix,
                                overlap=jnp.asarray([k], dtype=jnp.int32), frozen=jnp.asarray([fr], dtype=jnp.int32))
        else:
            fr = k
            kw = {"tti": jnp.float32(args.inpaint_tti)} if inp else {}
            out = sample_prefix(r, obs_m, num_steps=args.num_steps, action_prefix=act_prefix,
                                prefix_len=jnp.asarray([k], dtype=jnp.int32), **kw)
        outputs = policy._output_transform({"state": np.asarray(inputs["state"][0]), "actions": np.asarray(out[0])})
        a = np.asarray(outputs["actions"], dtype=np.float32)
        a[:fr] = p[:fr]  # 冻结的前缀原样返回 (变换来回有浮点误差)
        return a, (time.perf_counter() - t) * 1000.0, fr

    # 预热 (JAX 编译): 开服务前跑两次
    rng = np.random.default_rng(0)
    fake = {f"observation.images.{k}": rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for k in ("top_rgb", "left_rgb", "right_rgb")}
    fake["observation.state"] = np.zeros(12, dtype=np.float32)
    for _ in range(2):
        infer(fake)
        if joins:
            infer(fake, prefix=np.zeros((5, 12), dtype=np.float32), frozen=3)  # 带前缀的那条路径也先编译
    print(f"[openpi_server] 加载 + 编译 {time.time() - t0:.0f}s, 监听 http://{args.host}:{args.port}", flush=True)
    n = [0]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            if self.path == "/ping":
                resp = {"status": "ok"}
            elif self.path == "/infer_chunk":
                obs = deserialize(req["obs"])
                pre = req.get("initial_actions")
                cfg = req.get("inference_config") or {}
                prompt = cfg.get("prompt")  # M6 速度条件化: 指令里写速度; speed_label (数字) = 拼成同样格式的指令 (time_warp_dataset.speed_prompt)
                if not prompt and cfg.get("speed_label") is not None:
                    prompt = f"{PROMPT} at {float(cfg['speed_label']):.1f}x speed"
                a, ms, fr = infer(obs, prefix=pre, prompt=prompt, frozen=req.get("frozen_steps"))
                ate = int(cfg.get("actions_to_execute", 10))
                atk = int(cfg.get("actions_to_keep", 10))
                n[0] += 1
                kp = min(len(pre), horizon) if (pre and joins) else 0
                resp = {"actions": a[:ate].tolist(), "next_initial_actions": a[ate:ate + atk].tolist() or None,
                        "execute_in_n_steps": ate, "actions_to_keep": atk, "garment_type_pred": None,
                        "success_pred": None, "best_of_n_n_valid": None, "infer_ms": round(ms, 2), "inpaint_k": kp}
                log_f.write(json.dumps({"t": time.time(), "call": n[0], "infer_ms": resp["infer_ms"], "ate": ate, "atk": atk,
                                        "k_prefix": kp, "frozen": fr, "prompt": prompt}) + "\n")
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
    main()
