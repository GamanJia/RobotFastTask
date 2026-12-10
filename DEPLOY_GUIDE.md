# 真机部署与上机操作说明（2026-12-10 V3 最新版）

这份文档写给真机调试工程师，涵盖工作站几何要求、最新 V3 两面薄快递 + 展衣服务启动方式、控制器/Socket 对接代码、上机标定清单与现场排错。

注意：当前模型全在 Isaac Sim 仿真中训练，尚未完成物理真机联调。**不要跳过标定和低速试跑，不要在无人看守或无硬件急停的情况下直接全速运行。**

---

## 一、工作站几何与传感器要求

模型直接接收关节角与三路 RGB 图像，对机械臂基座位置、传送带高度和相机视角敏感。如真机台架与下述参数存在偏差，必须同步修改 `inference/ur3_fk_guard.py` 标定参数。

### 1. 机械臂与传送带坐标系

坐标系原点位于两臂中点正下方地面投影，传送带沿 `+X` 方向（从左向右）运行：

- **左 UR3 基座**：`(-0.360, +0.020, +0.932) m`（单位旋转，与世界系对齐）
- **右 UR3 基座**：`(+0.360, +0.020, +0.932) m`
- **传送带**：长 `4.0 m`、宽 `0.38 m`（`Y` 范围 `[0.18, 0.56] m`，中心 `0.37 m`），带面高度 **`belt_top_z = 1.020 m`**（高出基座 `88.0 mm`），线速度 **`0.05 m/s`**
- **夹爪**：AG-105-145 二指平行夹爪，开口行程 **`[0.000, 0.145] m`**（`0.00` 为全闭，`0.145` 为全开）

如果真机基座或带面高度不同，**必须同步修改 `inference/ur3_fk_guard.py` 中的 `BASE_LEFT`、`BASE_RIGHT`、`belt_top_z` 以及传送带边沿 `y0, y1`**。带面高度标定误差须控制在 `±0.5 mm` 以内。

### 2. 14 维本体状态与动作顺序（30 Hz 绝对位置控制）

`state`（长度 14，`float32`）和 `actions`（形状 `(48, 14)`，`float32`）顺序一致，关节单位为 **弧度（rad）**，夹爪单位为 **米（m）**：

| 索引 | 内容 | 说明 |
| :---: | :--- | :--- |
| `0–5` | 左 UR3 6 关节 | `shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3` |
| `6` | 左夹爪开度（米） | `[0.000, 0.145]` |
| `7–12` | 右 UR3 6 关节 | 顺序同左臂 |
| `13` | 右夹爪开度（米） | `[0.000, 0.145]` |

包裹任务默认待命位（Home）：
- 左臂：`[0.6606, -1.6588, 0.8682, -0.7802, -1.5708, -0.9101]`，夹爪 `0.140 m`
- 右臂：`[1.5139, -1.6588, 0.8682, -0.7802, -1.5708, -0.0569]`，夹爪 `0.140 m`
- 展衣任务待命位夹爪开度为 `0.070 m`。

### 3. 三路相机（30 Hz，`uint8` RGB）

- `main`：顶斜俯视 RealSense D435i，位置 `(0.0, 0.80, 1.48) m`，看 `(0.0, 0.30, 1.02) m`，分辨率 `640 × 480`。Visual Jev v2.2 裁剪 ROI `[0, 112, 640, 432]` 并缩放到 `448 × 224` 判定。
- `wrist_left` / `wrist_right`：装在左右夹爪底座上的 RealSense D405，分辨率 `320 × 240`。

> **注意**：OpenCV 读入默认为 BGR，送给推理服务前**必须转为 RGB**。

---

## 二、启动最新推理服务（2026-12-10 V3）

如未将公开底座放在默认目录，先配置环境变量：

```bash
export FLUX2_SRC_PATH="$(pwd)/third_party/flux2"
export FLUX2_MODEL_PATH="$(pwd)/models/pretrained/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors"
export FLUX2_AE_PATH="$(pwd)/models/pretrained/flux2_ae/ae.safetensors"
export QWEN_TEXT_CACHE_DIR="$(pwd)/models/subgoal_lut"
```

### 1. 启动 Visual Jev-2B v2.2 视觉大脑（三任务共用）

```bash
python3 -u inference/jev_policy_server.py \
  --lora-dir models/visual_jev_2b_v22 \
  --base-model-override models/pretrained/Qwen3.5-2B \
  --socket /tmp/ur3_jev.sock
```

- 显存约 `5.3 GB`，单次查询约 `60–75 ms`。
- 支持问题：`Q1_route`（`EMPTY / CLOTH / PARCEL / SOFT_PARCEL`）、`Q2_thin_box_stage1`、`Q2_soft_parcel_stage1`、`Q3_parcel_qr_up`、`Q3_soft_parcel_qr_up` 以及全量衣物展平题型。

### 2. 启动 V3 薄软包 + 薄硬盒策略服务（`ur3_multitask_mot_server.py`）

仓库已内置即用注册表 `inference/registry_v3_thin_parcel.json`（同时挂载 `soft` 与 `hard` 两个任务槽位）：

```bash
python3 -u inference/ur3_multitask_mot_server.py \
  --registry-json inference/registry_v3_thin_parcel.json \
  --lut-manifest models/subgoal_lut/dual_task_subgoal_lut_manifest.json \
  --default-task soft \
  --num-steps 3 \
  --socket /tmp/ur3_v3_parcel.sock
```

- **V3 软包和硬盒均使用默认流模式（`default`）+ `num_steps=3`**，**无需设置**旧版的 `IMAGEWAM_FLOW_MODE=zero`。
- 若显存只有 24 GB、只跑单赛道，可把 `registry_v3_thin_parcel.json` 复制一份只保留 `soft` 或 `hard` 一条记录（单槽约 `9.5 GB` 显存）。
- **强烈建议用 L40 / RTX 4090 并配合 `taskset` 绑独享 CPU 核**：使端到端请求中位延迟保持在 **`<= 145 ms`（`delay <= 5` 帧）**。本机 A40 实测延迟约 `240–265 ms`（`delay = 8` 帧）会导致未见薄包裹翻转成功率下降。

### 3. 启动展衣双专家服务（与 Visual Jev v2.2 完整兼容）

```bash
python3 -u inference/ur3_jev_adaptive_cloth_server.py \
  --run-dir models/cloth \
  --checkpoint models/cloth/cloth_long_r29_3way.pt \
  --short-checkpoint models/cloth/cloth_short_r30_s1500.pt \
  --expert-cache-device cpu \
  --lossless-expert-transfer \
  --jev-socket /tmp/ur3_jev.sock \
  --garment-prompt-mode \
  --short-exec 2 --short-seam 5 --short-num-steps 6 \
  --long-exec 5 --long-seam 8 --long-num-steps 4 \
  --fast-fk --batch-chunk-fk --fk-guard-mm 10.0 \
  --max-near-belt-descent-mm 12 --measured-descent-forecast \
  --early-stop-threshold 0.85 --early-stop-min-t 4.5 \
  --cloth-prefill-graph --cloth-vae-graph --cloth-full-graph \
  --socket /tmp/ur3_cloth.sock
```

---

## 三、真机 30 Hz 控制端对接方式（推荐直接使用 `V3ThinParcelController`）

### 方式 A（推荐）：直接调用封装好的锁定版闭环控制器

`inference/v3_thin_parcel_controller.py` 已完整封装与锁定评测一致的异步块调度、余弦拼缝、纯本体释放检测（`FACE_DOWN_FLIP -> PLACE_DONE_HOLD`）、软包近边安全走廊（`y_target = guard.y0 + 0.098`）、3D-FK 带面净空护栏（硬盒 `16 mm`，软包 `22 -> 95 mm` 释放抬升）及 `2.30 rad/s` 硬限速：

```python
import numpy as np
from inference.ur3_fk_guard import UR3FKClearanceGuard
from inference.v3_thin_parcel_controller import V3ThinParcelController

guard = UR3FKClearanceGuard(belt_top_z=1.020, fast_fk=True)
ctrl = V3ThinParcelController(
    jev_socket="/tmp/ur3_jev.sock",
    policy_socket="/tmp/ur3_v3_parcel.sock",
    guard=guard,
    exec_steps=8,
    seam_frames=4,
    max_joint_vel_rad_s=2.30,
)

# 每当有新包裹进入作业区时 reset 一次，然后按 30 Hz 循环调用 step()
ctrl.reset()
prev_cmd = home_cmd14.copy()
for frame in range(210):
    images = {
        "main": main_rgb_480x640_uint8,
        "wrist_left": left_rgb_240x320_uint8,
        "wrist_right": right_rgb_240x320_uint8,
    }
    target_cmd14 = ctrl.step(frame, images, measured_state14, prev_cmd)
    if ctrl.finished and ctrl.route == "CLOTH":
        # 交给展衣服务处理
        break
    if ctrl.finished and ctrl.route == "EMPTY":
        break
    send_to_ur3_and_grippers(target_cmd14)
    prev_cmd = target_cmd14
```

### 方式 B：直接调原始 Unix Socket 接口

若你的上位机已有自己的状态机，也可直接连 `AF_UNIX` Socket：

```python
from multiprocessing.connection import Client

# 1. Visual Jev v2.2 首帧路由 + 正反面判定
jev = Client("/tmp/ur3_jev.sock", family="AF_UNIX", authkey=b"ur3-visual-jev")
jev.send({
    "rgb": main_rgb_480x640_uint8,
    "questions": ["Q1_route", "Q2_soft_parcel_stage1", "Q2_thin_box_stage1"],
})
ans = {k: v["answer"] for k, v in jev.recv()["results"].items()}
# ans["Q1_route"] -> "EMPTY" | "CLOTH" | "PARCEL" | "SOFT_PARCEL"
# ans["Q2_soft_parcel_stage1"] / ans["Q2_thin_box_stage1"] -> "ALREADY_UP" | "FACE_DOWN_FLIP"

# 2. V3 动作策略服务（task_id 传 "soft" 或 "hard"；subgoal_id 传 "ALREADY_UP" / "FACE_DOWN_FLIP" / "PLACE_DONE_HOLD"）
pol = Client("/tmp/ur3_v3_parcel.sock", family="AF_UNIX", authkey=b"ur3-local-policy")
pol.send({
    "main": main_rgb_480x640_uint8,
    "wrist_left": left_rgb_240x320_uint8,
    "wrist_right": right_rgb_240x320_uint8,
    "state": state14_float32,
    "task_id": "soft",
    "subgoal_id": "FACE_DOWN_FLIP",
})
actions = pol.recv()["actions"]  # shape (48, 14), float32，发给真机前必须过 UR3FKClearanceGuard
```

---

## 四、上机前检查与分级试跑

1. **硬急停与力矩保护**：双臂独立急停放在手边；UR3 控制器首跑碰撞/力矩阈值调保守；核对传送带速度 `0.05 ± 0.005 m/s`。
2. **护栏静态塞尺验证（误差 `< 1.0 mm`）**：示教将左右手移至距带面实测 `15 mm / 12 mm / 10 mm`，运行 `guard.kinematic_gaps(side, q6, width_m)` 确认误差 `< 1 mm`。
3. **空载视觉与推理联调**：
   - 将真实薄软包（正/反面）、薄硬盒（正/反面）、空带放入 `[0, 112, 640, 432]` 视野内，确认 `Visual Jev v2.2` 的 `Q1_route`、`Q2` 与 `Q3` 全部判定准确；
   - 连续发送 50 次真机图 + 关节角给 `ur3_multitask_mot_server.py`，确认无 `NaN`、端到端请求延迟 `<= 145 ms`。
4. **分级限速试跑**：
   - 先 **30% 速度空跑** $\rightarrow$ **30%–60% 速度放正面朝上包裹**（确认 `ALREADY_UP` 免接触放行）$\rightarrow$ **60% 速度放反面薄硬盒 / 薄软包** $\rightarrow$ 连续 10 件无异常再放开至 **100%** 速度。

---

## 五、现场常见排查

| 现象 | 常见原因 | 处理办法 |
| :--- | :--- | :--- |
| Jev 启动报 `HFValidationError` | 未指定本地 `Qwen3.5-2B` 路径 | 启动时显式加 `--base-model-override models/pretrained/Qwen3.5-2B` |
| 报缺少 `FACE_DOWN_FLIP` / `PLACE_DONE_HOLD` subgoal | 使用了旧版 `subgoal_lut` | 重新运行 `download_models.sh` 拉取最新合并版 `models/subgoal_lut/` |
| 动作明显慢半拍或翻面中途停顿 | 推理延迟超过 180 ms（如 A40 占满或 CPU 争抢） | 换 L40/4090、用 `taskset` 绑独享 CPU 核，确保 `num_steps=3` 且无后台占卡 |
| 动作方向错误或瞬间乱甩 | 14 维顺序错、夹爪单位传了毫米、图传了 BGR、或混用了旧 `dataset_stats.json` | 对照 `models/SHA256SUMS.txt` 校验 `dataset_stats.json` 与 `.pt`；确认 BGR→RGB |
| 夹爪离带面两三厘米就提前抬起 | `belt_top_z` 标高过高 | 重新示教触带标定 `belt_top_z`（误差 `< 0.5 mm`） |

---

## 六、真机微调与后续在线 RL 演进

当前权重为 100% 仿真训练产出。真机首次跑通安全与标定链路后，若真实包装反光/摩擦/柔软度导致完成率有折扣：
1. **小样本真机 SFT**：遥操作采集 50–100 条真机成功轨迹，对相应赛道 `.pt` 做低学习率 LoRA 精调（并可顺带对 30–50 张真机画面微调 `visual_jev_2b_v22`）；
2. **在线残差 RL（推荐演进方向）**：冻结 4B `ImageWAM`，在 `V3ThinParcelController` 的 30 Hz 输出层叠加有界轻量残差策略（如 HIL-SERL / RRL-AC），直接复用 `Visual Jev v2.2` 的 `Q3` 作为零标注真机奖励函数、复用 `UR3FKClearanceGuard` 做探索安全护盾。
