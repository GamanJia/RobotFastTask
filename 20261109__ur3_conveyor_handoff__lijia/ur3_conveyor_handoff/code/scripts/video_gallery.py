#!/usr/bin/env python3
"""评测录像浏览页（服务器上跑）：扫 UniVTAC / UniVTAC45 的 eval_result、T1a 的 Factory / FORGE 回合录像、
T3 叠衣服的评测录像（eval_t3_timed.sh VIDEO=1）、E14 传送带叠衣服的训练集（策略录制）和测试集录像、
E13 示教停顿抖动的训练集（各档示教）和测试集（LIBERO 评测按记录的动作重放渲染）、E15 UR3 传送带展平 A / B / C 的 demo、T2 诊断录像，
生成一个能按 来源 / 任务 / 变体 / 运行 / 成功失败 筛选的网页。

    python3 video_gallery.py build               # 生成 data.json + index.html，补齐缩略图（前台）
    python3 video_gallery.py serve --port 18765  # 先生成索引，再在 127.0.0.1 上起服务（缩略图在后台补）

Mac 上一条命令：bash scripts/gallery.sh（ssh 隧道 + 起服务 + 打开浏览器）。
只读评测结果目录；产物（索引、缩略图、T2 转码）全在 $RUNS/video_gallery/。
只用标准库 + 系统 ffmpeg，不需要激活任何 conda 环境。
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote

PROJ = os.environ.get("PROJ") or os.environ["E15_PKG"]
RUNS = os.environ.get("RUNS") or f"{PROJ}/runs"
GAL = os.environ.get("GAL_DIR") or f"{RUNS}/video_gallery"
# 11-09 交接包：GAL_ONLY=e15b,e15c 只扫这几个来源（e15 = 展平 A，e15b = B，e15c = C；别的来源的 key 见 build_index），
# src/ 下的软链改成相对路径，整个目录挪到别的机器上也能用。不设就和以前一样扫全部
ONLY = {k for k in os.environ.get("GAL_ONLY", "").split(",") if k}


def want(key):
    return not ONLY or key in ONLY
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video_gallery.html")

# (key, eval_result 目录, Isaac Sim 版本)
UNIVTAC = [("univtac", f"{PROJ}/third_party/UniVTAC/eval_result", "5.1"),
           ("univtac45", f"{PROJ}/third_party/UniVTAC45/eval_result", "4.5")]
# T2 诊断（diag_t2_pipesorting.sh RECORD=1）：cv2 写的 mpeg4，浏览器放不了，要转成 H.264
T2_VIDEOS = f"{RUNS}/parcel_sortation/diag/videos"
T2_LOGS = f"{RUNS}/parcel_sortation"
T2_SIM = "5.0"  # cgy_groot_n1 = Isaac Sim 5.0 + Isaac Lab 2.2
# T1a Track A（t1a_record_episodes.py）：<任务>/<存档>_s<种子>/ 下每回合一条 H.264 录像 + metadata.json
T1A_ROOT = f"{RUNS}/high_precision_assemble/t1a_videos"
T1A_RE = re.compile(r"^(\d+)_(success|failed)\.mp4$")  # 录制中的 <回合>.part.mp4 不算
# T3 叠衣服（eval_t3_timed.sh VIDEO=1，queue_t3_videos.sh）：m5/<TAG>[/<类型>]/videos/ 下每回合一条 H.264 + episodes.jsonl，
# 配置在同一个评测目录（或上一级）的 cfg.json
T3_ROOT = f"{RUNS}/fast_manipulation/m5"
T3_TYPES = {"top_long": "长袖上衣", "top_short": "短袖上衣", "pant_long": "长裤", "pant_short": "短裤"}

# E14 传送带叠衣服（fast_manipulation/conveyor/，实验记录在本地 fast_manipulation/conveyor/实验记录.md）：
#   测试集 test/<条件>/<类型 | tops | pants>/videos/、训练集（策略录制）record/<批次>[/<类型 | 带速>]/videos/，
#   每回合一条 H.264 + episodes.jsonl（官方判定）。录成示教的回合在录制目录的
#   demos/<衣服>_<进程>_<序号>_<存盘时间>/meta/rollout_info.json 里，按 衣服名 + 步数 + 存盘时间最近 对上录像
#   （回合步数是按 LeHome 的判定间隔取整的，只按步数会对错）。
E14_ROOT = f"{RUNS}/fast_manipulation/conveyor"
E14_TEST = {  # 测试目录 -> (工况, 模型, 作废原因；空 = 有效)。没列的目录按目录名显示
    "zs_m0": ("M0 静止传送带", "零样本", ""),
    "zs_m0waithome": ("M0 + 原地等 76 步", "零样本", ""),
    "zs_m0wait": ("M0 + 原地等待", "零样本", "保持姿态不对、只等了 56 步"),
    "zs_m1": ("M1 走停", "零样本", "送料时机械臂扫乱衣服"),
    "zs_m1fix": ("M1 走停", "零样本", "保持姿态不对，长袖有 12 个坏回合"),
    "zs_m1home": ("M1 走停", "零样本", ""),
    "zs_m2v01": ("M2 边走边叠 1 cm/s", "零样本", ""),
    "ft_v1_m1": ("M1 走停", "v1 续训", "保持姿态不对"),
    "ft_v1_m2v01": ("M2 边走边叠 1 cm/s", "v1 续训", ""),
    "ft_v2_m1": ("M1 走停", "v2 续训", "保持姿态不对"),
    "ft_v2_m1home": ("M1 走停", "v2 续训", ""),
    "ft_v2_m2v01": ("M2 边走边叠 1 cm/s", "v2 续训", ""),
    "ft_v3_m1": ("M1 走停", "v3 续训", ""),
    "ft_v3_m2v01": ("M2 边走边叠 1 cm/s", "v3 续训", ""),
}
E14_COND_ORDER = ["M0 静止传送带", "M0 + 原地等 76 步", "M0 + 原地等待", "M1 走停", "M2 边走边叠 1 cm/s"]
E14_MODEL_ORDER = ["零样本", "v1 续训", "v2 续训", "v3 续训"]
E14_TRAIN = {  # 录制批次 -> (说明, 进了哪几版训练集, 旧环境的问题；空 = 没问题)。都是原模型（零样本）录的
    "m1_first": ("M1 第一批（停位误差 ±2 / ±1 cm）", "v1", "送料没关碰撞、保持姿态不对"),
    "m1_extra": ("M1 补录（停位误差 ±2 / ±1 cm）", "v1", "送料没关碰撞、保持姿态不对"),
    "m1_big": ("M1 大批（停位误差只加在软复位回合）", "v1", "送料没关碰撞、保持姿态不对"),
    "m1_noerr": ("M1 不加停位误差", "v1", "送料没关碰撞、保持姿态不对"),
    "m1_fix": ("M1 关了送料碰撞重录", "v2、v3", "保持姿态不对"),
    "m1_pantlong": ("M1 补录长裤", "v3", "保持姿态不对"),
    "m2_sweep": ("M2 带速扫描", "v1、v2、v3", ""),
    "m2_rec": ("M2 边走边叠", "v1、v2、v3", ""),
    "m2_pantlong": ("M2 补录长裤", "v3", ""),
}

VID_RE = re.compile(r"^(\d+)(?:_(success|failed|error))?\.mp4$")
RES_OF = {"success": "success", "failed": "failed", "fail": "failed", "error": "error"}
# train_config 名里的后缀 -> 页面上的标签（含义见 UniVTAC_复现报告.md）
TAGS = {"all": "双相机", "bestck": "最优存档", "s4000": "4000 步", "freeze": "freeze",
        "scrach": "scrach", "bottlehead": "bottlehead"}


# E13 示教里的停顿、抖动和多余动作（docs/E13_示教停顿抖动/）：
#   训练集 = 各档的 LeRobot 数据集（$T3_DATA/lerobot/work/e13/<基准>_<档>/videos/...），只放主相机（LeHome 俯视、LIBERO 第三人称）。
#     J1、J3（抖动只加在标签里）的录像是 C2 的硬链接，画面一模一样，不重复放。
#   测试集 = LIBERO 评测：评测没录像，按 steps_pass*/ 里记录的动作在同样的初始状态上重放渲染（fm/e13/libero_render_evals.py），
#     放在 $RUNS/fast_manipulation/e13/eval_videos/<评测>/pass<遍>/。
#   LeHome 的布料仿真重放复现不了：E13 都跑完以后重新评一小批、开录像（10-27 用户定，jobs.txt 里 TAG=video 的两行，
#     每件衣服 1 回合），在 $RUNS/fast_manipulation/e13/eval/L-*_video/videos/（eval_t3_timed.sh VIDEO=1，格式同 T3 录像）。
E13_DATA = os.environ.get("T3_DATA", f"{PROJ}/data/fast_manipulation") + "/lerobot/work/e13"
E13_VIDS = f"{RUNS}/fast_manipulation/e13/eval_videos"
E13_EVAL = f"{RUNS}/fast_manipulation/e13/eval"
E13_LEVELS = {"C2": "C2 干净", "C2b": "C2b 干净（换种子重训）", "P10": "P10 停顿 +10%", "P30": "P30 停顿 +30%",
              "J1": "J1 标签轻抖动", "J3": "J3 标签重抖动", "R10": "R10 多余动作 +10%",
              "C2R": "C2R 重新渲染（J1V 的对照）", "J1V": "J1V 看得见的轻抖动"}
E13_TRAIN_SETS = [  # (数据集, 基准, 档, 说明)
    ("lehome_C2", "LeHome", "C2", "4 类衣服 1000 条示教，走同一条流水线重新编码，不加东西；J1、J3 只在动作标签里加抖动，画面和这个一样"),
    ("lehome_P10", "LeHome", "P10", "在示教里插停顿（开头、做决定的地方、随机），加 10% 时长"),
    ("lehome_P30", "LeHome", "P30", "在示教里插停顿（开头、做决定的地方、随机），加 30% 时长"),
    ("lehome_R10", "LeHome", "R10", "手张开时往回退一段再走回来，加 10% 时长"),
    ("libero_C2", "LIBERO", "C2", "IPEC 版 LIBERO-10 的 3 个任务 102 条示教，重新编码，不加东西；J1、J3 只在动作标签里加抖动，画面和这个一样"),
    ("libero_P10", "LIBERO", "P10", "在示教里插停顿，加 10% 时长"),
    ("libero_P30", "LIBERO", "P30", "在示教里插停顿，加 30% 时长"),
    ("libero_R10", "LIBERO", "R10", "手张开时往回退一段再走回来，加 10% 时长"),
    ("libero_C2R", "LIBERO", "C2R", "原版示教在我们的仿真里重放、重新渲染，不加抖动（重放也成功的 82 条）"),
    ("libero_J1V", "LIBERO", "J1V", "同样 82 条，动作加轻抖动（0.7 厘米）真的执行，重新渲染"),
]
E13_LEHOME_SEG = [(0, 250, "top_short"), (250, 500, "top_long"), (500, 750, "pant_short"), (750, 1000, "pant_long")]
E13_LIBERO_TASKS = {"put the black bowl in the bottom drawer of the cabinet and close it": "抽屉",
                    "put the white mug on the left plate and put the yellow and white mug on the right plate": "两杯",
                    "put both moka pots on the stove": "摩卡壶"}
E13_MODELS = {"pi": "π0.5", "gf": "GR00T 冻结视觉", "gu": "GR00T 放开视觉"}
# E15 UR3 双臂传送带衣服展平（docs/E15_UR3传送带衣服展平/）：脚本专家的 demo。每个 demo 一个目录
# e15/demos/<名字>/{demo.mp4, info.json}，demo.mp4 是主视角 | 旁观（上排）+ 右腕 | 左腕（下排）拼起来的
E15_ROOT = f"{RUNS}/fast_manipulation/e15"
# E15-B（UR3 传送带展平 B，docs/E15B_UR3传送带展平B/）：短袖、衣服一开始就在带上、20 s 左右，demo 在 e15b/demos/<名字>/（同上）
E15B_ROOT = f"{RUNS}/fast_manipulation/e15b"
# E15-C（UR3 传送带展平 C，用户 11-05）：前面同 B，拉开以后往里（往机械臂这边）往上扬、再快速往下放，demo 在 e15c/demos/<名字>/（同上）
E15C_ROOT = f"{RUNS}/fast_manipulation/e15c"


def log(msg):
    print(f"[gallery] {msg}", flush=True)


def url_of(*parts):
    return "/".join(quote(p) for p in "/".join(parts).split("/"))


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_log(path):
    """UniVTAC 的 log.log：开头有 Eval Config（JSON），结尾有 Final Result。"""
    try:
        with open(path, "rb") as f:
            head = f.read(65536).decode("utf-8", "ignore")
            f.seek(max(0, os.fstat(f.fileno()).st_size - 8192))
            tail = f.read().decode("utf-8", "ignore")
    except OSError:
        return {}, ""
    cfg = {}
    m = re.search(r"Eval Config: (\{.*?\n\})", head, re.S)
    if m:
        try:
            cfg = json.loads(m.group(1))
        except ValueError:
            pass
    m = re.search(r"Final Result: (\d+/\d+\([\d.]+%\))", tail)
    return cfg, (m.group(1) if m else "")


def variant_of(cfg, sim):
    name = cfg.get("train_config_name")
    if not name:
        return f"未知配置 · Isaac {sim}"
    toks = re.sub(r"^cgy_", "", name).split("_")
    official = toks[0] == "official"
    parts = ["作者权重" if official else "自训",
             "纯视觉" if "vision" in toks else "触觉 UniVTAC"]
    if not official:
        tags = [TAGS[t] for t in toks if t in TAGS]
        if "tactile" in toks and "full" in toks:
            tags.append("tactile_full")
        m = re.match(r"u45(?:n\d+)?s(\d+)$", toks[0])
        if m:
            tags.append(f"种子 {m.group(1)}")
        if tags:
            parts.append(" / ".join(tags))
        if cfg.get("expert_data_num"):
            parts.append(f"{cfg['expert_data_num']} 条演示")
    parts.append(f"Isaac {sim}")
    return " · ".join(parts)


def thumb_of(video):
    return "thumbs/" + hashlib.sha1(video.encode()).hexdigest()[:16] + ".jpg"


def scan_univtac(key, root, sim, runs, eps, jobs):
    for run_dir in sorted(glob.glob(f"{root}/*/*/*/*/")):
        rel = os.path.relpath(run_dir, root)  # ACT/insert_HDMI/deploy/2026-10-15_06:41:35
        policy, task, _mode, stamp = rel.split("/")
        vids = sorted(glob.glob(f"{run_dir}video/*.mp4"))
        if not vids:
            continue
        cfg, final = read_log(f"{run_dir}log.log")
        meta = read_json(f"{run_dir}metadata.json") or {}
        ri = len(runs)
        cnt = Counter()
        for v in vids:
            m = VID_RE.match(os.path.basename(v))
            if not m:
                continue
            seed, md = m.group(1), meta.get(m.group(1)) or {}
            res = m.group(2) or RES_OF.get(md.get("result"), "unknown")
            cnt[res] += 1
            pose = md.get("rel_pose")
            th = thumb_of(v)
            ep = {"r": ri, "s": int(seed), "res": res,
                  "v": url_of("src", key, os.path.relpath(v, root)), "t": th,
                  "st": md.get("cost_step"),
                  "sec": round(md["cost_time"]) if md.get("cost_time") is not None else None,
                  "p": [round(x * 1000, 1) for x in pose[:3]] if pose else None}
            # 放不了的录像标出来、不做缩略图：empty = 评测写出的空文件（几百字节、没有视频流）；
            # broken = 上次做缩略图时 ffmpeg 读不了（评测中途被杀、没写完）
            mark = f"{GAL}/{th[:-4]}.bad"
            if os.path.getsize(v) < 1024:
                ep["bad"] = "empty"
            elif os.path.exists(mark) and os.path.getmtime(mark) >= os.path.getmtime(v):
                ep["bad"] = "broken"
            else:
                jobs.append((v, f"{GAL}/{th}"))
            if "bad" in ep:
                cnt[ep["bad"]] += 1
            eps.append(ep)
        runs.append({"id": f"{key}/{rel}", "src": key, "sim": sim, "task": cfg.get("task_name") or task,
                     "policy": policy, "variant": variant_of(cfg, sim),
                     "config": cfg.get("train_config_name", "（没有日志）"),
                     "ts": re.sub(r"^\d{4}-(\d\d-\d\d)_(\d\d:\d\d).*", r"\1 \2", stamp),
                     "final": final, "n": sum(v for k, v in cnt.items() if k in RES_OF.values() or k == "unknown"),
                     "cnt": dict(cnt),
                     "pose_note": "末态相对位姿 x/y/z（mm）"})


def scan_t2(runs, eps, jobs):
    vids = sorted(glob.glob(f"{T2_VIDEOS}/*.mp4"),
                  key=lambda p: int(re.search(r"_(\d+)\.mp4$", p).group(1)) if re.search(r"_(\d+)\.mp4$", p) else 0)
    if not vids:
        return
    # 录像文件名每次诊断都复用；取最新一份写过它们的日志
    txt, log_name = "", ""
    for lg in sorted(glob.glob(f"{T2_LOGS}/*.log"), key=os.path.getmtime, reverse=True):
        with open(lg, errors="ignore") as f:
            t = f.read()
        if "Writing video to:" in t and T2_VIDEOS in t:
            txt, log_name = t, os.path.basename(lg)
            break

    def arg(name):
        m = re.search(rf"\b{name}=([\w.\-]+)", txt)
        return m.group(1) if m else "?"

    diag = {}  # rollout 序号 -> env 0 的那一行（录像只录 env 0）
    for m in re.finditer(r"^DIAG r=(\d+) env=00 dx=(\S+) dy=(\S+) dz=(\S+) \S+ (OK|FAIL.*)$", txt, re.M):
        diag[int(m.group(1))] = m.groups()[1:]
    os.makedirs(f"{GAL}/t2", exist_ok=True)
    ri = len(runs)
    cnt = Counter()
    for v in vids:
        k = int(re.search(r"_(\d+)\.mp4$", v).group(1))
        out = f"{GAL}/t2/{os.path.basename(v)}"
        if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(v):
            subprocess.run(["nice", "-n", "19", "ffmpeg", "-v", "error", "-y", "-i", v, "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out], check=True)
        d = diag.get(k)
        res = "unknown" if d is None else ("success" if d[3] == "OK" else "failed")
        cnt[res] += 1
        th = thumb_of(out)
        jobs.append((out, f"{GAL}/{th}"))
        eps.append({"r": ri, "s": k, "res": res, "v": url_of("t2", os.path.basename(v)), "t": th,
                    "st": None, "sec": None,
                    "p": [round(float(x) * 1000, 1) for x in d[:3]] if d else None,
                    "note": d[3] if d and d[3] != "OK" else ""})
    runs.append({"id": f"t2/{log_name or 'diag'}", "src": "t2", "sim": T2_SIM, "task": "pipesorting",
                 "policy": "GR00T N1",
                 "variant": f"GR00T N1 微调 · rl{arg('rollout_length')} fb{arg('num_feedback_actions')} "
                            f"dn{arg('denoising_steps')} seed{arg('seed')} · Isaac {T2_SIM}",
                 "config": arg("checkpoint_name"),
                 "ts": time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(vids[0]))),
                 "final": "", "n": sum(cnt.values()), "cnt": dict(cnt),
                 "pose_note": "env 0 管子→蓝筐偏差 dx/dy/dz（mm）；只录 env 0 第一视角，序号 = rollout 批次",
                 "pose_lbl": "dx/dy/dz", "ep_lbl": "rollout"})


def t1a_note(md, meta):
    """卡片上的一句话：成功写首次达标在第几步；失败写哪条判据没过（阈值来自 metadata）。"""
    if not md:
        return ""
    first, parts = md.get("first_success_step"), []
    if md.get("result") == "success":
        parts.append(f"第 {first} 步首次达标" if first else "")
    else:
        xy, dz = md.get("xy_mm"), md.get("dz_mm")
        txy, tdz = meta.get("thr_xy_mm", 2.5), meta.get("thr_dz_mm")
        if xy is not None and xy >= txy:
            parts.append(f"xy 偏 {xy:.1f} mm（阈值 {txy:g}）")
        if dz is not None and tdz is not None and dz >= tdz:
            parts.append(f"没到位 dz {dz:+.1f} mm（阈值 {tdz:g}）")
        if md.get("yaw_deg") is not None and md["yaw_deg"] >= 0 and meta.get("task_name") == "nut_thread":
            parts.append(f"没拧到位 yaw {md['yaw_deg']:+.0f}°")
        if md.get("ever_success"):
            parts.append(f"第 {first} 步达标过、末步又出界")
    if md.get("success_pred") is not None:
        parts.append(f"策略自评 {md['success_pred']:.2f}")
    return "；".join(p for p in parts if p)


def scan_t1a(runs, eps, jobs):
    for meta_path in sorted(glob.glob(f"{T1A_ROOT}/*/*/metadata.json")):
        run_dir = os.path.dirname(meta_path)
        rel = os.path.relpath(run_dir, T1A_ROOT)  # factory_peg_insert/ep200_s0
        meta = read_json(meta_path) or {}
        mds = meta.get("episodes") or {}
        ri = len(runs)
        cnt = Counter()
        for v in sorted(glob.glob(f"{run_dir}/*.mp4")):
            m = T1A_RE.match(os.path.basename(v))
            if not m:
                continue
            idx, res = m.groups()
            md = mds.get(idx) or {}
            th = thumb_of(v)
            cnt[res] += 1
            ep = {"r": ri, "s": int(idx), "res": res, "v": url_of("src", "t1a", os.path.relpath(v, T1A_ROOT)),
                  "t": th, "st": md.get("first_success_step"), "sec": None,
                  "p": [round(md[k], 1) for k in ("dx_mm", "dy_mm", "dz_mm")] if "dx_mm" in md else None,
                  "note": t1a_note(md, meta)}
            mark = f"{GAL}/{th[:-4]}.bad"
            if os.path.getsize(v) < 1024:
                ep["bad"] = "empty"
            elif os.path.exists(mark) and os.path.getmtime(mark) >= os.path.getmtime(v):
                ep["bad"] = "broken"
            else:
                jobs.append((v, f"{GAL}/{th}"))
            if "bad" in ep:
                cnt[ep["bad"]] += 1
            eps.append(ep)
        n = cnt["success"] + cnt["failed"]
        if not n:
            continue
        sim = ".".join(str(meta.get("isaac_sim", "5.1")).split(".")[:2])
        al = meta.get("all_envs") or {}
        final = (f"全部 {meta.get('num_envs')} env：{al['successes']}/{al['episodes']} = {al['rate']:.1%}"
                 if al.get("episodes") else "")
        if meta.get("train_success"):
            final += f"｜训练日志 {meta['train_success']}"
        if not meta.get("complete"):
            final += "（录制中）"
        stamp = meta.get("finished") or meta.get("updated") or meta.get("started") or ""
        runs.append({"id": f"t1a/{rel}", "src": "t1a", "sim": sim, "task": meta.get("task") or rel.split("/")[0],
                     "policy": "rl_games PPO（LSTM）",
                     "variant": " · ".join([meta.get("title", rel.split("/")[0]),
                                            f"{meta.get('ckpt_label', '?')} 存档",
                                            *(["确定性动作"] if meta.get("deterministic") else []),
                                            f"Isaac {sim}"]),
                     "config": os.path.basename(meta.get("checkpoint", "")) or rel,
                     "ts": re.sub(r"^\d{4}-(\d\d-\d\d) (\d\d:\d\d).*", r"\1 \2", stamp),
                     "final": final, "n": n, "cnt": dict(cnt),
                     "pose_note": f"末态 held→target 偏差 dx/dy/dz（mm）；判据 xy < {meta.get('thr_xy_mm', 2.5):g}"
                                  f"、dz < {meta.get('thr_dz_mm', '?')}",
                     "pose_lbl": "dx/dy/dz", "st_lbl": "首次达标", "ep_lbl": "回合"})


def t3_variant(cfg):
    """cfg.json（eval_t3_timed.sh 写的）-> 页面上的变体名，如 "第一名 π0.5 · 异步 · 实测延迟 · 关 best-of-N"。"""
    if cfg.get("policy") == "ours":
        parts = [f"我们的 π0.5（{os.path.basename(str(cfg.get('ours_ckpt', '')).rstrip('/')) or '?'} 步）"]
    else:
        parts = ["第一名 π0.5"]
    parts.append({"sync": "同步", "async": "异步"}.get(cfg.get("mode"), str(cfg.get("mode"))))
    d = cfg.get("delay")
    parts.append("实测延迟" if d == "measured" else "零延迟" if d in (0, "0") else f"延迟 {d} 步")
    ov = cfg.get("overrides") or {}
    if ov.get("num_rollout_candidates") == 1:
        parts.append("关 best-of-N")
    if (cfg.get("server") or {}).get("cfg_disabled"):
        parts.append("关 CFG")
    if cfg.get("speed") not in (None, 1, 1.0):
        parts.append(f"{cfg['speed']:g}× 执行")
    return " · ".join(parts + ["Isaac 5.1"])


def scan_t3(runs, eps, jobs):
    for jl in sorted(glob.glob(f"{T3_ROOT}/*/videos/episodes.jsonl") + glob.glob(f"{T3_ROOT}/*/*/videos/episodes.jsonl")):
        vdir = os.path.dirname(jl)
        run_dir = os.path.dirname(vdir)
        rel = os.path.relpath(run_dir, T3_ROOT)  # vid_sync_meas（或 <前缀>_<配置>/<类型>）
        cfg = read_json(f"{run_dir}/cfg.json") or read_json(f"{os.path.dirname(run_dir)}/cfg.json") or {}
        done = any("__DONE__" in (open(p, errors="ignore").read()[-400:] if os.path.exists(p) else "")
                   for p in (f"{run_dir}/run.log",))
        recs = {}
        with open(jl) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if os.path.exists(f"{vdir}/{r.get('file', '')}"):
                    recs[r["file"]] = r  # 看门狗重跑同一件衣服时以最后一次为准
        by_type = {}
        for r in recs.values():
            by_type.setdefault(r.get("garment_type", "?"), []).append(r)
        for gtype, rs in sorted(by_type.items()):
            ri = len(runs)
            cnt = Counter()
            for k, r in enumerate(sorted(rs, key=lambda x: (x["garment"], x.get("episode", 0))), 1):
                v = f"{vdir}/{r['file']}"
                res = "success" if r.get("success") else "failed"
                th = thumb_of(v)
                cnt[res] += 1
                ep = {"r": ri, "s": k, "res": res, "v": url_of("src", "t3", os.path.relpath(v, T3_ROOT)), "t": th,
                      "st": r.get("steps"), "sec": round(r["nominal_s"]) if r.get("nominal_s") is not None else None,
                      "p": None, "note": f"{r['garment']}" + (f" 第 {r['episode'] + 1} 回合" if r.get("episode") else "")
                                         + (f" · {r['nominal_s']:.1f} 标称秒" if r.get("nominal_s") is not None else "")}
                mark = f"{GAL}/{th[:-4]}.bad"
                if os.path.getsize(v) < 1024:
                    ep["bad"] = "empty"
                elif os.path.exists(mark) and os.path.getmtime(mark) >= os.path.getmtime(v):
                    ep["bad"] = "broken"
                else:
                    jobs.append((v, f"{GAL}/{th}"))
                if "bad" in ep:
                    cnt[ep["bad"]] += 1
                eps.append(ep)
            n = cnt["success"] + cnt["failed"]
            stamp = min(r.get("time", "") for r in rs)
            runs.append({"id": f"t3/{rel}/{gtype}", "src": "t3", "sim": "5.1",
                         "task": f"叠衣服·{T3_TYPES.get(gtype, gtype)}", "policy": "π0.5",
                         "variant": t3_variant(cfg), "config": rel,
                         "ts": re.sub(r"^\d{4}-(\d\d-\d\d) (\d\d:\d\d).*", r"\1 \2", stamp),
                         "final": f"{cnt['success']}/{n}" + ("" if done else "（录制中）"), "n": n, "cnt": dict(cnt),
                         "pose_note": "每件衣服 1 回合；30 帧 = 1 标称秒（LeHome 每步只推进 1/90 物理秒，troubleshooting #33）",
                         "st_lbl": "", "ep_lbl": "回合"})


def e14_runs(kind):
    """[(录像目录, 相对 E14_ROOT 的运行目录)]：kind = test | record；test/_aborted/ 下是中途作废的，不收。"""
    out = []
    for jl in sorted(glob.glob(f"{E14_ROOT}/{kind}/*/videos/episodes.jsonl") +
                     glob.glob(f"{E14_ROOT}/{kind}/*/*/videos/episodes.jsonl")):
        vdir = os.path.dirname(jl)
        rel = os.path.relpath(os.path.dirname(vdir), E14_ROOT)
        if not rel.startswith("test/_aborted"):
            out.append((vdir, rel))
    return out


def e14_records(vdir):
    """episodes.jsonl 里录像文件还在的回合；同名文件（换进程重跑同一件衣服的同一回合）以最后一次为准。"""
    recs = {}
    with open(f"{vdir}/episodes.jsonl") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if os.path.exists(f"{vdir}/{r.get('file', '')}"):
                recs.pop(r["file"], None)
                recs[r["file"]] = r
    return list(recs.values())


def e14_demos(run_dir):
    """录制目录里录成示教的回合：[(衣服, 步数, 存盘时间 epoch 秒, 示教目录名)]。"""
    out = []
    for f in glob.glob(f"{run_dir}/demos/*/meta/rollout_info.json"):
        r = read_json(f) or {}
        name = os.path.basename(os.path.dirname(os.path.dirname(f)))
        m = re.search(r"_(\d{9,})$", name)
        out.append((r.get("garment"), r.get("steps"), int(m.group(1)) if m else None, name))
    return out


def e14_match_demos(recs, demos):
    """{录像文件: 示教目录名}：同一件衣服、同样步数、存盘时间离录像写完的时间最近（10 分钟以内）的那条，一条示教只配一个回合。"""
    out, used = {}, set()
    for r in recs:
        if not r.get("success"):
            continue
        try:
            t = time.mktime(time.strptime(r.get("time", ""), "%Y-%m-%d %H:%M:%S"))  # 服务器本地时间，和存盘的 epoch 同一个钟
        except ValueError:
            continue
        cands = [(abs(ts - t), name) for g, st, ts, name in demos
                 if g == r["garment"] and st == r.get("steps") and ts is not None and name not in used and abs(ts - t) < 600]
        if cands:
            name = min(cands)[1]
            used.add(name)
            out[r["file"]] = name
    return out


def e14_status(done, vdir, running, stopped):
    """"" = 跑完；最近 3 小时还有新录像 = running（还在跑）；否则 = stopped（中途停了）。"""
    if done:
        return ""
    try:
        recent = time.time() - os.path.getmtime(f"{vdir}/episodes.jsonl") < 3 * 3600
    except OSError:
        recent = False
    return running if recent else stopped


def e14_ep(ri, k, vdir, r, note, jobs, cnt):
    v = f"{vdir}/{r['file']}"
    res = "success" if r.get("success") else "failed"
    th = thumb_of(v)
    cnt[res] += 1
    ep = {"r": ri, "s": k, "res": res, "v": url_of("src", "e14", os.path.relpath(v, E14_ROOT)), "t": th,
          "st": r.get("steps"), "sec": None, "p": None, "note": note}
    mark = f"{GAL}/{th[:-4]}.bad"
    if os.path.getsize(v) < 1024:
        ep["bad"] = "empty"
    elif os.path.exists(mark) and os.path.getmtime(mark) >= os.path.getmtime(v):
        ep["bad"] = "broken"
    else:
        jobs.append((v, f"{GAL}/{th}"))
    if "bad" in ep:
        cnt[ep["bad"]] += 1
    return ep


def e14_note(r):
    ep = f" 第 {r['episode'] + 1} 回合" if r.get("episode") is not None else ""
    sec = f" · {r['nominal_s']:.1f} 秒" if r.get("nominal_s") is not None else ""
    return f"{r['garment']}{ep}{sec}"


def scan_e14(runs, eps, jobs):
    """页面上的顺序：测试集有效的在前（按 工况、模型 排），作废的放最后；训练集按录制批次的先后。"""
    items = []  # (排序键, 运行, 这次运行的录像)
    # 测试集：每件衣服只留最后 3 回合（同 fm/conveyor/summarize_test.py：换进程重评过的衣服以后来的为准）
    for vdir, rel in e14_runs("test"):
        run_dir = os.path.dirname(vdir)
        parts = rel.split("/")  # test/<条件>/<类型 | tops | pants | top_long_r2>
        cond, model, bad = E14_TEST.get(parts[1], (parts[1], "?", ""))
        if parts[1] == "zs_m1fix" and parts[2].endswith("_r2"):
            bad = "保持姿态不对（长袖、短袖整类重评的那一路）"
        variant = f"{cond} · {model}" + (f" · 作废（{bad}）" if bad else "")
        done = "__DONE__" in (open(f"{run_dir}/test.log", errors="ignore").read()[-600:]
                              if os.path.exists(f"{run_dir}/test.log") else "")
        per_g = {}
        for r in e14_records(vdir):
            per_g.setdefault(r["garment"], []).append(r)
        by_type = {}
        for g, rs in per_g.items():
            for r in rs[-3:]:
                by_type.setdefault(r.get("garment_type", "?"), []).append(r)
        for gtype, rs in sorted(by_type.items()):
            cnt, mine = Counter(), []
            for k, r in enumerate(sorted(rs, key=lambda x: (x["garment"], x.get("episode", 0))), 1):
                mine.append(e14_ep(-1, k, vdir, r, e14_note(r), jobs, cnt))
            n = cnt["success"] + cnt["failed"]
            key = (1 if bad else 0, E14_COND_ORDER.index(cond) if cond in E14_COND_ORDER else 99,
                   E14_MODEL_ORDER.index(model) if model in E14_MODEL_ORDER else 99, rel, gtype)
            items.append((key, {"id": f"e14_test/{rel}/{gtype}", "src": "e14_test", "sim": "5.1",
                         "task": f"传送带·{T3_TYPES.get(gtype, gtype)}", "policy": "π0.5", "variant": variant,
                         "config": rel, "ts": re.sub(r"^\d{4}-(\d\d-\d\d) (\d\d:\d\d).*", r"\1 \2",
                                                    min(r.get("time", "") for r in rs)),
                         "final": f"{cnt['success']}/{n}" + e14_status(done, vdir, "（还在跑）", "（中途停了）")
                                  + (f"；作废：{bad}" if bad else ""),
                         "n": n, "cnt": dict(cnt),
                         "pose_note": "测试集：官方种子 42，每件衣服 3 回合；M1 开头约 2.5 秒是送料，M0 + 等待开头约 2.5 秒原地不动",
                         "st_lbl": "", "ep_lbl": "回合"}, mine))
    # 策略录制（训练数据从这里挑）：录制时每个回合都录了像，成功失败都收进来看；只有"录成示教"的回合进了训练集
    # （timed_eval.Recorder._save_rollout：回合结束时折叠条件全部满足、900 步以内，才存进 demos/；
    #  scripts/build_conveyor_train.sh 只读 demos/）。失败的、叠成了但结尾又散开或太慢的，都没进训练集
    for vdir, rel in e14_runs("record"):
        run_dir = os.path.dirname(vdir)
        parts = rel.split("/")  # record/<批次>[/<类型 | v<带速>>]
        what, used, bad = E14_TRAIN.get(parts[1], (parts[1], "?", ""))
        if len(parts) > 2 and parts[2].startswith("v"):
            what += f" {float(parts[2][1:]) * 100:g} cm/s"
        variant = f"{what} · 进 {used}" + (f" · 旧环境（{bad}）" if bad else "")
        done = "__DONE__" in (open(f"{run_dir}/record.log", errors="ignore").read()[-600:]
                              if os.path.exists(f"{run_dir}/record.log") else "")
        recs = e14_records(vdir)
        demo_of = e14_match_demos(recs, e14_demos(run_dir))
        by_type = {}
        for r in recs:
            by_type.setdefault(r.get("garment_type", "?"), []).append(r)
        for gtype, rs in sorted(by_type.items()):
            cnt, n_demo, mine = Counter(), 0, []
            for k, r in enumerate(sorted(rs, key=lambda x: (x["garment"], x.get("episode", 0), x.get("time", ""))), 1):
                note = e14_note(r)
                if r.get("success"):
                    d = demo_of.get(r["file"])
                    n_demo += bool(d)
                    note += (f" · 录成示教，进了训练集（{used}）" if d
                             else " · 叠成了但没录成示教（结尾又散开，或超过 900 步），没进训练集")
                else:
                    note += " · 失败，没进训练集"
                mine.append(e14_ep(-1, k, vdir, r, note, jobs, cnt))
            n = cnt["success"] + cnt["failed"]
            key = (2, list(E14_TRAIN).index(parts[1]) if parts[1] in E14_TRAIN else 99, 0, rel, gtype)
            items.append((key, {"id": f"e14_train/{rel}/{gtype}", "src": "e14_train", "sim": "5.1",
                         "task": f"传送带·{T3_TYPES.get(gtype, gtype)}", "policy": "π0.5 原模型（零样本）录制",
                         "variant": variant, "config": rel,
                         "ts": re.sub(r"^\d{4}-(\d\d-\d\d) (\d\d:\d\d).*", r"\1 \2", min(r.get("time", "") for r in rs)),
                         "final": f"叠成 {cnt['success']}/{n} · 录成示教 {n_demo} 条（进训练集的只有这些）"
                                  + e14_status(done, vdir, "（录制中）", "（中途停了）"),
                         "n": n, "cnt": dict(cnt),
                         "pose_note": "策略录制：原模型在传送带上跑的每个回合都录了像；成功、最后仍叠好、900 步以内的才录成示教，进训练集",
                         "st_lbl": "", "ep_lbl": "回合"}, mine))
    for _, run, mine in sorted(items, key=lambda x: x[0]):
        ri = len(runs)
        for e in mine:
            e["r"] = ri
        eps.extend(mine)
        runs.append(run)


def e13_ep(ri, k, video, rel_key, rel, res, steps, note, jobs, cnt, sec=None):
    th = thumb_of(video)
    cnt[res] += 1
    ep = {"r": ri, "s": k, "res": res, "v": url_of("src", rel_key, rel), "t": th, "st": steps, "sec": sec, "p": None, "note": note}
    mark = f"{GAL}/{th[:-4]}.bad"
    if os.path.getsize(video) < 1024:
        ep["bad"] = "empty"
    elif os.path.exists(mark) and os.path.getmtime(mark) >= os.path.getmtime(video):
        ep["bad"] = "broken"
    else:
        jobs.append((video, f"{GAL}/{th}"))
    if "bad" in ep:
        cnt[ep["bad"]] += 1
    return ep


def e13_events(c, ramp, fps):
    """corruption.json 里一条示教的停顿 / 来回，换算成在录像里第几秒（时间线同 fm/e13/corrupt_demos.build_positions）。"""
    h, out, p, parts = ramp // 2, 0, 0, []
    for e in c.get("events") or []:
        kind, t, x = e["kind"], e["t"], e["x"]
        if kind == "start":
            parts.append(f"开头停 {x / fps:.1f} 秒")
            out += x
            continue
        out += (t - h - p) + ramp  # 正常放到减速起点，再减速
        if kind == "pause":
            parts.append(f"{out / fps:.1f} 秒处停 {x / fps:.1f} 秒" + ("（抓放前后）" if e.get("where") == "decision" else ""))
            out += x + ramp
        else:  # retrace：往回退 x 个源帧再走回来
            parts.append(f"{out / fps:.1f} 秒处往回退一段再走回来（{(2 * x + 2 * ramp) / fps:.1f} 秒）")
            out += 2 * x + 2 * ramp
        p = t + h
    return parts


def e13_match_note(r):
    """fm/e13/libero_render_evals.py 的 match：exact 一模一样 / close 基本一样（成败一样、末端差不到 1 厘米）/ off 对不上。"""
    err = r.get("eef_err")
    d = r.get("done_step_replay")
    if r["match"] == "exact":
        return "重放和评测一模一样"
    early = f"，重放早 {r['steps'] - d} 步判成功" if d and r["success"] and d < r["steps"] else ""
    if r["match"] == "close":
        return f"重放和评测基本一样（末端最多差 {err * 1000:.1f} 毫米{early}）"
    why = ("评测成功、重放没成功" if r["success"] and not d else "评测没成功、重放成功了" if d and not r["success"]
           else f"末端最多差 {err * 100:.1f} 厘米" if err is not None else "没法比")
    return f"重放和评测对不上（{why}），录像只能当参考"


def scan_e13(runs, eps, jobs):
    """E13 训练集（各档示教，主相机）和测试集（LIBERO 评测的重放渲染）。"""
    items = []
    for order, (ds, bench, level, what) in enumerate(E13_TRAIN_SETS):
        root = f"{E13_DATA}/{ds}"
        info, cor = read_json(f"{root}/meta/info.json"), read_json(f"{root}/meta/corruption.json")
        if not info or not cor or not os.path.exists(f"{root}/meta/episodes.jsonl"):
            continue
        cam = "observation.images.top_rgb" if bench == "LeHome" else "observation.images.image"
        by_ep = {e["episode_index"]: e for e in cor.get("episodes", [])}
        groups = {}
        for line in open(f"{root}/meta/episodes.jsonl"):
            m = json.loads(line)
            i = m["episode_index"]
            c = by_ep.get(i, {})
            src = c.get("src_episode", i)
            if bench == "LeHome":
                g = next((t for a, b, t in E13_LEHOME_SEG if a <= src < b), "?")
                gname = T3_TYPES.get(g, g)
            else:
                gname = E13_LIBERO_TASKS.get(m["tasks"][0], m["tasks"][0][:20])
            rel = info["video_path"].format(episode_chunk=i // info["chunks_size"], video_key=cam, episode_index=i)
            if os.path.exists(f"{root}/{rel}"):
                groups.setdefault(gname, []).append((i, m, c, f"{ds}/{rel}"))
        created = (cor.get("summary") or {}).get("created", "")
        ramp = ((cor.get("summary") or {}).get("params") or {}).get("ramp", 0)
        for gname, rows in groups.items():
            cnt, mine = Counter(), []
            for k, (i, m, c, rel) in enumerate(rows, 1):
                fps = info["fps"]
                bits = [f"源示教 {c.get('src_episode', i)}" + (f"（{c['raw_demo']}）" if c.get("raw_demo") else ""),
                        f"{m['length'] / fps:.1f} 秒" + (f"（原来 {c['n_in'] / fps:.1f} 秒）" if c.get("added") else "")]
                bits += e13_events(c, ramp, fps)
                if c.get("jitter"):
                    bits.append(f"动作抖动 {c['jitter'].get('rms_path_m', 0) * 100:.1f} 厘米")
                mine.append(e13_ep(-1, k, f"{E13_DATA}/{rel}", "e13data", rel, "success", m["length"],
                                   " · ".join(bits), jobs, cnt))
            items.append(((0, bench, order, gname), {
                "id": f"e13_train/{ds}/{gname}", "src": "e13_train", "sim": "5.1" if bench == "LeHome" else "MuJoCo",
                "task": f"E13 {bench}·{gname}", "policy": "示教", "variant": E13_LEVELS[level], "config": ds,
                "ts": re.sub(r"^\d{4}-(\d\d-\d\d) (\d\d:\d\d).*", r"\1 \2", created),
                "final": f"{len(rows)} 条示教 · {what}", "n": len(rows), "cnt": dict(cnt),
                "pose_note": "训练集：主相机（LeHome 俯视，LIBERO 第三人称）", "st_lbl": "", "ep_lbl": "示教"}, mine))
    # 测试集：LIBERO 评测按记录的动作重放渲染出来的录像
    for jl in sorted(glob.glob(f"{E13_VIDS}/*/pass*/episodes.jsonl")):
        vdir = os.path.dirname(jl)
        name, pas = os.path.basename(os.path.dirname(vdir)), os.path.basename(vdir)
        mm = re.match(r"B-(pi|gf|gu)-([A-Za-z0-9]+)_(\d+)_zero$", name)
        if not mm:
            continue
        model, level, step = E13_MODELS.get(mm.group(1), mm.group(1)), mm.group(2), mm.group(3)
        lv_order = list(E13_LEVELS).index(level) if level in E13_LEVELS else 99
        last = {}
        for line in open(jl):
            if line.strip():
                r = json.loads(line)
                last[(r["task"], r["trial"])] = r  # 重新渲染过的以最后一行为准
        recs = [r for r in last.values() if r.get("v") == 2]
        by_task = {}
        for r in recs:
            if os.path.exists(f"{vdir}/{r['file']}"):
                by_task.setdefault(r["task_cn"], []).append(r)
        for tname, rows in by_task.items():
            cnt, mine, n_match = Counter(), [], Counter()
            for k, r in enumerate(sorted(rows, key=lambda x: x["trial"]), 1):
                n_match[r["match"]] += 1
                note = f"初始状态 {r['trial']} · {r['steps'] / 20:.1f} 秒 · " + e13_match_note(r)
                if r.get("error"):
                    note += f" · 评测出错：{r['error'][:80]}"
                rel = f"{name}/{pas}/{r['file']}"
                mine.append(e13_ep(-1, k, f"{E13_VIDS}/{rel}", "e13vid", rel, "success" if r["success"] else "failed",
                                   r["steps"], note, jobs, cnt))
            n = cnt["success"] + cnt["failed"]
            items.append(((1, model, lv_order, tname), {
                "id": f"e13_test/{name}/{pas}/{tname}", "src": "e13_test", "sim": "MuJoCo", "task": f"E13 LIBERO·{tname}",
                "policy": model, "variant": f"{E13_LEVELS.get(level, level)} · {model}", "config": f"{name} {pas}",
                "ts": re.sub(r"^\d{4}-(\d\d-\d\d) (\d\d:\d\d).*", r"\1 \2", recs[0].get("eval_time", "")) if recs else "",
                "final": f"评测成功 {cnt['success']}/{n}（第 {pas[4:]} 遍）· 重放和评测一模一样 {n_match['exact']}、"
                         f"基本一样 {n_match['close']}、对不上 {n_match['off']}"
                         + ("（π0.5 的动作评测时只按 float32 存了，重放有细微偏差）" if mm.group(1) == "pi" else ""),
                "n": n, "cnt": dict(cnt),
                "pose_note": "测试集：LIBERO-10 的 3 个任务各 50 个初始状态；评测没录像，按记录的动作在同样的初始状态上重放渲染"
                             "（左：第三人称，右：腕部相机）",
                "st_lbl": "", "ep_lbl": "回合"}, mine))
    # 测试集：LeHome 补录的一小批（重新评的，开了录像；摆放和正式评测的回合不一样）
    for jl in sorted(glob.glob(f"{E13_EVAL}/L-*_video/videos/episodes.jsonl")):
        vdir = os.path.dirname(jl)
        name = os.path.basename(os.path.dirname(vdir))
        mm = re.match(r"L-(pi|gf|gu)-([A-Za-z0-9]+)_(\d+)_video$", name)
        if not mm:
            continue
        model, level = E13_MODELS.get(mm.group(1), mm.group(1)), mm.group(2)
        lv_order = list(E13_LEVELS).index(level) if level in E13_LEVELS else 99
        lp = f"{RUNS}/fast_manipulation/e13/logs/eval_{name}.log"
        done = os.path.exists(lp) and "__DONE__" in open(lp, errors="ignore").read()[-2000:]
        recs = {}
        for line in open(jl):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if os.path.exists(f"{vdir}/{r.get('file', '')}"):
                recs[r["file"]] = r  # 换进程重跑同一件衣服时以最后一次为准
        by_type = {}
        for r in recs.values():
            by_type.setdefault(r.get("garment_type", "?"), []).append(r)
        for gtype, rs in by_type.items():
            cnt, mine = Counter(), []
            for k, r in enumerate(sorted(rs, key=lambda x: (x["garment"], x.get("episode", 0))), 1):
                note = r["garment"] + (f" · {r['nominal_s']:.1f} 标称秒" if r.get("nominal_s") is not None else "")
                rel = os.path.relpath(f"{vdir}/{r['file']}", E13_EVAL)
                mine.append(e13_ep(-1, k, f"{vdir}/{r['file']}", "e13eval", rel, "success" if r.get("success") else "failed",
                                   r.get("steps"), note, jobs, cnt))
            n = cnt["success"] + cnt["failed"]
            items.append(((2, model, lv_order, gtype), {
                "id": f"e13_test/{name}/{gtype}", "src": "e13_test", "sim": "5.1", "task": f"E13 LeHome·{T3_TYPES.get(gtype, gtype)}",
                "policy": model, "variant": f"{E13_LEVELS.get(level, level)} · {model}", "config": name,
                "ts": re.sub(r"^\d{4}-(\d\d-\d\d) (\d\d:\d\d).*", r"\1 \2", min(r.get("time", "") for r in rs)),
                "final": f"{cnt['success']}/{n} · 重新评的一小批（每件衣服 1 回合，开了录像），摆放和正式评测的回合不一样"
                         + ("" if done else "（录制中）"),
                "n": n, "cnt": dict(cnt), "pose_note": "LeHome 测试集：4 类 × 12 件（10 件见过 + 2 件没见过）；30 帧 = 1 标称秒",
                "st_lbl": "", "ep_lbl": "回合"}, mine))
    for _, run, mine in sorted(items, key=lambda x: x[0]):
        ri = len(runs)
        for e in mine:
            e["r"] = ri
        eps.extend(mine)
        runs.append(run)


def link_sources():
    os.makedirs(f"{GAL}/src", exist_ok=True)
    for key, root in [(k, r) for k, r, _ in UNIVTAC] + [("t1a", T1A_ROOT), ("t3", T3_ROOT), ("e14", E14_ROOT),
                                                         ("e13data", E13_DATA), ("e13vid", E13_VIDS), ("e13eval", E13_EVAL),
                                                         ("e15", E15_ROOT), ("e15b", E15B_ROOT),
                                                         ("e15c", E15C_ROOT)]:
        if not want(key[:3] if key.startswith("e13") else key):
            continue
        ln = f"{GAL}/src/{key}"
        target = os.path.relpath(root, f"{GAL}/src") if ONLY else root
        if os.path.islink(ln) and os.readlink(ln) != target:
            os.remove(ln)
        if not os.path.lexists(ln) and os.path.isdir(root):
            os.symlink(target, ln)


def scan_e15(runs, eps, jobs, key="e15", root=E15_ROOT, task="UR3 传送带展平 A（长袖）",
              pose_note="主视角是镜像的：右臂在画面左边，衣服在画面里从右往左走。覆盖率 = 俯视面积 ÷ 平铺面积；"
                        "相对 = 覆盖率 ÷ 0.883（平铺的衣服原样放到带上就是 0.883），fling2 按相对 ≥ 0.95 算达标"):
    """E15 demo：info.json 里有覆盖率（松手前 / 最终）、种子、重力和说明；success 由 e15_demo_info.py 判
    （fling2：相对平铺在带上 ≥ 0.95；10-28 的 lift demo：覆盖率 ≥ 0.8；B 的 quick：衣身展平率 ≥ 0.90（11-03 起，有 body.json 的），之前覆盖率 ≥ 0.98）。key / root：A 是 e15，B 是 e15b。"""
    vids = sorted(glob.glob(f"{root}/demos/*/demo.mp4"))
    if not vids:
        return
    ri, cnt, mine = len(runs), Counter(), []
    for k, v in enumerate(vids, 1):
        info = read_json(os.path.join(os.path.dirname(v), "info.json")) or {}
        res = "success" if info.get("success") else "failed"
        cnt[res] += 1
        th = thumb_of(v)
        mine.append({"r": ri, "s": k, "res": res, "v": url_of("src", key, os.path.relpath(v, root)), "t": th,
                     "st": None, "sec": info.get("duration_s"), "p": None,
                     "note": f"{os.path.basename(os.path.dirname(v))} · {info.get('note', '')}"})
        jobs.append((v, f"{GAL}/{th}"))
    eps.extend(mine)
    runs.append({"id": f"{key}_demo", "src": f"{key}_demo", "sim": "6.1", "task": task, "policy": "脚本专家",
                 "variant": "demo（上排：主视角 D435i | 旁观；下排：右腕 | 左腕 D405）", "config": f"{os.path.basename(root)}/demos",
                 "ts": time.strftime("%m-%d %H:%M", time.localtime(max(os.path.getmtime(v) for v in vids))),
                 "final": f"达标的 {cnt['success']}/{len(vids)}", "n": len(vids), "cnt": dict(cnt),
                 "pose_note": pose_note,
                 "st_lbl": "", "ep_lbl": "demo"})


def build_index():
    os.makedirs(f"{GAL}/thumbs", exist_ok=True)
    link_sources()
    runs, eps, jobs = [], [], []
    for key, root, sim in UNIVTAC:
        if os.path.isdir(root) and want(key):
            scan_univtac(key, root, sim, runs, eps, jobs)
    for key, scan in (("t1a", scan_t1a), ("t3", scan_t3), ("e14", scan_e14), ("e13", scan_e13), ("e15", scan_e15)):
        if want(key):
            scan(runs, eps, jobs)
    if want("e15b"):
        scan_e15(runs, eps, jobs, key="e15b", root=E15B_ROOT, task="UR3 传送带展平 B（短袖 / 长袖 / 长裤 / 短裤）",
             pose_note="主视角是镜像的：右臂在画面左边，衣服在画面里从右往左走。录像一开始衣服团已经在带上（揉团那几秒没录）。"
                       "覆盖率 = 俯视面积 ÷ 这件衣服平放到带上落平的俯视面积（1.0 = 和平铺一样）。11-03 起上衣按衣身展平率判"
                       "（不算两只袖子，用户 11-03：袖子叠得不好也无所谓，保证速度和衣身展平），裤子按整条裤子的展平率判，"
                       "用户 11-03 定 ≥ 0.90 算够；之前的按整件覆盖率 ≥ 0.98。衣服都是 LeHome 的：短袖、长袖、长裤、短裤各两件")
    if want("e15c"):
        scan_e15(runs, eps, jobs, key="e15c", root=E15C_ROOT, task="UR3 传送带展平 C（往里扬、快速放下）",
             pose_note="主视角是镜像的：右臂在画面左边，衣服在画面里从右往左走。前面和 B 一样（左手揪起来、右手在空中抓另一个角、两手拉开），"
                       "拉开以后不往前扬，改成往里（往机械臂这边）往上扬一下，再快速往下放到带上松手（用户 11-05 的想法：这样衣服会在空中展平）。"
                       "仿真里衣服没有在空中展开（没有空气托着，重力 2 g），竖直放下会堆成一团（vert_*）；"
                       "改成一边往下放一边往外扫（sweep_*），衣服从近侧铺到远侧。"
                       "11-06 照用户的说法改成往里收一点、斜着往机械臂这边铺（slant_* 从 B 原来拉开的地方起，slantfar_* 拉开到更远的地方起）："
                       "放得快的时候机械臂跟不上，手实际是先往里收完、再往下落，又堆起来，有的还滑出近侧带边。"
                       "11-07 照用户说的只用两件短袖、从衣服团开始（pile_*，放法和 sweep_* 一样）：衣服挂得干净时能铺到 0.8–0.9，"
                       "挂成对折的就铺不平；最后两只手停在衣服上方，主视角被挡住。"
                       "drag_*（11-07）：左手拎到位以后不停，接着往下游慢慢拖、等右手抓住第二个角再停，想让衣身一直张着；"
                       "12 条小试没看出挂成对折变少（有时衣身张开了，却在拉开时要翻过上沿的那一边）。"
                       "clean_*（11-08）：挑给训练集的干净示教，都是普通 C（不拖）、两件短袖、从衣服团开始，"
                       "5.5 s 内做完、衣身展平率 ≥ 0.8（用户 11-07 定的标准）；按这个标准大约 5 条里挑出 1 条。"
                       "dirty_<标签>_*（11-09）：清洗时要扔掉的典型回合，标签见 label_runs.py（grasp_fail 没抓住放弃、slow 超过 5.5 s、"
                       "not_flat 展平率 < 0.8、stall 中间两只手同时停住又接着动），说明开头写了标签和原因。"
                       "展平率和 B 一样算（上衣不算袖子，裤子算整条），别的组 ≥ 0.90 算够。"
                       "标题里写了平铺开局的只看放衣服这一段，不算任务数据")
    if want("t2"):
        scan_t2(runs, eps, jobs)
    data = {"generated": time.strftime("%Y-%m-%d %H:%M"), "runs": runs, "eps": eps}
    tmp = f"{GAL}/data.json.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, f"{GAL}/data.json")
    shutil.copyfile(TEMPLATE, f"{GAL}/index.html")
    log(f"索引：{len(runs)} 次运行，{len(eps)} 条录像 -> {GAL}/index.html")
    return jobs


def make_thumb(job):
    """末帧当缩略图（成功/失败看末态最直观）；太短取不到末帧时退回首帧。"""
    src, dst = job
    tmp = dst[:-4] + ".tmp.jpg"
    err = ""
    for seek in (["-sseof", "-0.5"], []):
        # -threads 1：共用节点，别让每个 ffmpeg 都按 128 核开线程
        r = subprocess.run(["nice", "-n", "19", "ffmpeg", "-v", "error", "-y", "-threads", "1", *seek, "-i", src,
                            "-frames:v", "1", "-vf", "scale=480:-2", "-q:v", "5", "-threads", "1", tmp],
                           capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 0:
            os.replace(tmp, dst)
            return ""
        err = (r.stderr.strip().splitlines() or [f"rc={r.returncode}"])[-1]
    if os.path.exists(tmp):
        os.remove(tmp)
    open(dst[:-4] + ".bad", "w").close()  # 下次 build 把它标成"没写完"，不再重试
    return f"{os.path.relpath(src, PROJ)}: {err}"


def make_thumbs(jobs, workers):
    todo = [j for j in jobs if not os.path.exists(j[1]) or os.path.getmtime(j[1]) < os.path.getmtime(j[0])]
    if not todo:
        return
    log(f"补缩略图 {len(todo)} 张（{workers} 路并行，nice 19）")
    t0, done, bad = time.time(), 0, []
    with ThreadPoolExecutor(workers) as ex:
        for err in ex.map(make_thumb, todo):
            done += 1
            if err:
                bad.append(err)
            if done % 500 == 0:
                log(f"  缩略图 {done}/{len(todo)}")
    log(f"缩略图完成：{done - len(bad)} 张，失败 {len(bad)}，用时 {time.time() - t0:.0f} s（刷新网页即可看到）")
    for e in bad[:5]:
        log(f"  失败（多半是评测中途被杀、没写完的录像）：{e}")
    if len(bad) > 5:
        log(f"  ……其余 {len(bad) - 5} 条略")


class Handler(SimpleHTTPRequestHandler):
    """静态文件 + HTTP Range（标准库的 http.server 不支持 Range，浏览器里视频就没法拖进度条）。"""

    def __init__(self, *a, **k):
        super().__init__(*a, directory=GAL, **k)

    def log_message(self, *a):
        pass

    def end_headers(self):
        if self.path.split("?")[0].endswith(("/", ".html", ".json")):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def send_head(self):
        self._left = None
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        if not rng or os.path.isdir(path):
            return super().send_head()
        m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(404)
            return None
        size = os.fstat(f.fileno()).st_size
        if not m or m.groups() == ("", ""):
            f.close()
            return super().send_head()
        a, b = m.groups()
        start, end = (max(0, size - int(b)), size - 1) if a == "" else (int(a), min(int(b), size - 1) if b else size - 1)
        if start >= size or start > end:
            f.close()
            self.send_error(416)
            return None
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        f.seek(start)
        self._left = end - start + 1
        return f

    def copyfile(self, src, dst):
        try:
            if self._left is None:
                return super().copyfile(src, dst)
            while self._left > 0:
                buf = src.read(min(1 << 16, self._left))
                if not buf:
                    break
                dst.write(buf)
                self._left -= len(buf)
        except (BrokenPipeError, ConnectionResetError):
            pass  # 拖进度条时浏览器会主动断开旧请求


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            super().handle_error(request, client_address)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "serve"])
    ap.add_argument("--port", type=int, default=18765)
    ap.add_argument("--workers", type=int, default=8, help="缩略图并行数（每个 ffmpeg 单线程）")
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("[gallery] 找不到 ffmpeg")
    jobs = build_index()
    if args.cmd == "build":
        make_thumbs(jobs, args.workers)
        return
    try:
        httpd = Server(("127.0.0.1", args.port), Handler)
    except OSError as e:
        sys.exit(f"[gallery] 端口 {args.port} 起不来（{e}）——换一个：PORT=18766 bash scripts/gallery.sh")
    threading.Thread(target=make_thumbs, args=(jobs, args.workers), daemon=True).start()
    log(f"服务已起：服务器 127.0.0.1:{args.port}（经隧道在 Mac 上打开 http://localhost:{args.port}/）。Ctrl-C 结束")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("已停止")


if __name__ == "__main__":
    main()
