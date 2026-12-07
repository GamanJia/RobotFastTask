# 真机部署与上机操作说明

这份文档写给真机调试工程师，涵盖工作站几何要求、服务启动方式、Socket 对接格式、上机前标定和现场排错。

注意：当前模型全在仿真里训练，没有在真机上做过物理联调。**不要跳过标定和低速试跑，不要在无人看守或没有硬急停的情况下直接全速运行。**

---

## 一、工作站几何与传感器要求

模型直接吃关节角和三路图像，对机械臂基座位置、传送带高度和相机视角敏感。如果真机台架跟下面参数差得比较远，护栏参数必须改，策略也建议先做小样本微调。

### 1. 机械臂与传送带坐标系

坐标系原点在两臂中点正下方地面投影，传送带沿 `+X` 方向（从左往右）走：

- **左 UR3 基座**：`(-0.360, +0.020, +0.932) m`（单位旋转，与世界系对齐）
- **右 UR3 基座**：`(+0.360, +0.020, +0.932) m`
- **传送带**：长 `4.0 m`、宽 `0.38 m`（`Y` 范围 `[0.18, 0.56] m`，中心 `0.37 m`），带面高度 **`belt_top_z = 1.020 m`**（高出基座 `88.0 mm`），线速度 **`0.05 m/s`**
- **夹爪**：AG-105-145 二指平行夹爪，开口行程 **`[0.000, 0.145] m`**（`0.00` 为全闭，`0.145` 为全开）

如果真机基座或带面高度和上面不一样，**必须同步改 `inference/ur3_fk_guard.py` 里的 `BASE_LEFT`、`BASE_RIGHT` 和 `belt_top_z`**。带面高度标定误差要控制在 `±0.5 mm` 以内，否则清隙护栏不准。

### 2. 14 维本体状态与动作顺序（30 Hz 绝对位置控制）

发给策略的 `state`（长度 14，`float32`）和策略吐出来的 `actions`（形状 `(48, 14)`，`float32`）用同一套顺序，关节单位全是 **弧度（rad）**，夹爪单位全是 **米（m）**：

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

- `main`：顶斜俯视 RealSense D435i，位置 `(0.0, 0.80, 1.48) m`，看 `(0.0, 0.30, 1.02) m`，分辨率 `640 × 480`。Visual Jev 会从中裁 `[0, 112, 640, 432]` 区域做判断。
- `wrist_left` / `wrist_right`：装在左右夹爪底座上的 RealSense D405，分辨率 `320 × 240`。

注意：OpenCV 读出来的图默认是 BGR，送给推理服务前**一定要先转成 RGB**。服务端内部会把三路图拼成 `288 × 256` 送进 ImageWAM，调用方不用自己拼。

---

## 二、启动推理服务

先设置好公开底座路径（如果已经放在 `models/pretrained/` 和 `third_party/` 默认位置，可以省略）：

```bash
export FLUX2_SRC_PATH="$(pwd)/third_party/flux2"
export FLUX2_MODEL_PATH="$(pwd)/models/pretrained/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors"
export FLUX2_AE_PATH="$(pwd)/models/pretrained/flux2_ae/ae.safetensors"
export QWEN_TEXT_CACHE_DIR="$(pwd)/models/subgoal_lut"
```

### 1. 启动 Visual Jev-2B v2.1（所有任务共用）

```bash
python3 -u inference/jev_policy_server.py \
  --lora-dir models/visual_jev_2b_v21 \
  --base-model-override models/pretrained/Qwen3.5-2B \
  --socket /tmp/ur3_jev.sock
```

显存约 `5.3 GB`，单次推理约 `75 ms`。只在来料入区和展衣收尾时调，不卡 30 Hz 控制周期。

### 2. 启动软袋 / 硬盒 / 多任务服务（`ur3_multitask_mot_server.py`）

先写一个 `registry.json`（以软袋主力 `Soft_V14` 为例，要同时挂硬盒的话往数组里加一条即可）：

```json
[
  {
    "task_id": "soft_parcel_flip",
    "run_dir": "./models/soft_parcel",
    "checkpoint": "./models/soft_parcel/soft_v14_anchored241_s1500.pt",
    "stats_json": "./models/soft_parcel/dataset_stats.json",
    "default_subgoal_id": "SOFT_PARCEL_FACE_DOWN_FLIP"
  }
]
```

启动软袋主力 `Soft_V14`（注意必须设 `IMAGEWAM_FLOW_MODE=zero`）：

```bash
IMAGEWAM_FLOW_MODE=zero python3 -u inference/ur3_multitask_mot_server.py \
  --registry-json registry.json \
  --lut-manifest models/subgoal_lut/dual_task_subgoal_lut_manifest.json \
  --default-task soft_parcel_flip \
  --num-steps 3 \
  --soft-full-graph \
  --socket /tmp/ur3_soft.sock
```

- 如果不想设 `IMAGEWAM_FLOW_MODE=zero`，直接把 `checkpoint` 换成 `soup_soft_v12_s1500_50_s2000_50.pt`，去掉环境变量就行，验证集均值一样是 76.7%。
- 软袋执行节拍用 `exec=8, seam=3, ODE=3`，带面清隙下限设 **`12 mm`**。
- **不要给软袋开重抓（`--enable-retry`）和视觉前馈对齐（`--belt-latency-lead`）**：我们在 L40 上测过，这两项会打断正常翻面或拉高延迟，反而把成功率从 76.7% 拉到 55–60%。
- **延迟要求**：推理进程建议 `taskset` 绑独享 CPU 核，确保端到端请求 P95 `< 135 ms`。超过 `145 ms` 掉点很明显。

### 3. 启动展衣双专家服务（`ur3_jev_adaptive_cloth_server.py`）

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

- **双专家缓存必须放 `cpu`（`--expert-cache-device cpu`）**：只在首帧换一次权重，后续 0 开销。不要在 48 GB 以内的卡上设成 `cuda`，显存挤爆反而掉 5–7 个点。
- 想试长袖备选的话，把 `--checkpoint` 换成 `models/cloth/cloth_long_r39_unified_s1000.pt`。

---

## 三、真机控制端怎么接 Socket

所有服务都走 Python 标准库 `multiprocessing.connection.Client`（Unix Domain Socket）：

```python
from multiprocessing.connection import Client
import numpy as np

# 1. 调视觉路由（物体刚入区时调一次）
jev = Client("/tmp/ur3_jev.sock", family="AF_UNIX", authkey=b"ur3-visual-jev")
jev.send({"rgb": main_rgb_480x640_uint8, "questions": ["Q1_route", "Q2_soft_parcel_stage1"]})
jev_resp = jev.recv()
# jev_resp["results"]["Q1_route"]["answer"] -> "EMPTY" | "CLOTH" | "PARCEL" | "SOFT_PARCEL"

# 2. 调底层策略服务（每 exec_steps 帧异步请求一次）
pol = Client("/tmp/ur3_soft.sock", family="AF_UNIX", authkey=b"ur3-local-policy")
pol.send({
    "main": main_rgb_480x640_uint8,
    "wrist_left": left_rgb_240x320_uint8,
    "wrist_right": right_rgb_240x320_uint8,
    "state": q14_float32,              # 当前 14 维状态（弧度 + 米）
    "task_id": "soft_parcel_flip",
    "subgoal_id": "SOFT_PARCEL_FACE_DOWN_FLIP",
})
resp = pol.recv()
actions = resp["actions"]              # shape (48, 14), float32
```

拿到 `actions` 后，**发给机械臂前再过一道 `UR3FKClearanceGuard`**（`inference/ur3_fk_guard.py`）：

```python
from inference.ur3_fk_guard import UR3FKClearanceGuard
guard = UR3FKClearanceGuard(fast_fk=True)
safe_actions, n_edited = guard.guard_action_chunk(actions, min_gripper_clr_m=0.012)
```

三任务状态机的完整调度逻辑可以参考 `inference/workstation_daemon.py`。

---

## 四、上机前检查与分级试跑

按顺序过一遍，不要跳步：

1. **硬急停与力矩保护**：双臂独立硬件急停放在手边；UR3 控制器把首跑力矩/碰撞阈值调保守；核对传送带速度 `0.05 ± 0.005 m/s`。
2. **护栏静态塞尺验证（误差必须 `< 1.0 mm`）**：示教把左右手移到距带面实测 `15 mm / 12 mm / 10 mm`（全开和闭合各测一次），跑 `guard.kinematic_gaps(side, q6, width_m)`，确认计算值和塞尺读数差不到 1 mm。如果指尖换过胶垫或尺寸跟 AG-105-145 不一样，必须重导 `ur3_fk_clearance_cache.npz`。
3. **空载视觉与推理联调**：
   - 把三种实际物料放到静止传送带上，看主视画面里物料是否落在 `[0, 112, 640, 432]` 框内，确认 `jev_policy_server.py` 分类和正反面判断全对。
   - 连发 50 次真机图 + 关节角给策略服务，确认输出无 `NaN`、延迟达标（Soft `< 95 ms`，Cloth `< 85 ms`）、护栏后所有路点清隙正常。
4. **分级限速试跑**：
   - 先 **30% 速度空跑**（不放料），看从待命位出发、块接缝和异常回零是否顺滑。
   - 再 **30% → 60% 速度放单件测试**：先放正面朝上的软袋（确认直接放行不误抓）→ 再放反面普通塑料袋 → 再放单件短袖。全程盯最低清隙（硬件底线 `7.5 mm`，低于 `9.0 mm` 就停机查标定）。
   - 60% 速度连跑 10 件无磕碰、无急停，再放开到 **100%** 速度。

---

## 五、现场常见问题排查

| 现象 | 常见原因 | 处理办法 |
| :--- | :--- | :--- |
| Jev 启动报 `HFValidationError` | `base_model` 路径没指对 | 启动时显式加 `--base-model-override /你的/Qwen3.5-2B` |
| 软袋老抓空或动作明显慢半拍 | CUDA Graph 没生效，或者机器后台太忙导致延迟飙过 145 ms | 确认加了 `--soft-full-graph` 且单步在 ~55 ms；绑独享 CPU 核；确认没开 retry / lead |
| 动作方向反了或一上来乱甩 | 14 维顺序错了、夹爪单位传成毫米、或者图像传了 BGR | 核对 0–5 左臂、6 左爪（米）、7–12 右臂、13 右爪（米）；确认图是 RGB；确认没混用别的任务的 `dataset_stats.json` |
| 夹爪离带面两三厘米就提前闭合 | `belt_top_z` 标高了，触发护栏提前抬臂 | 重新用示教器触带标定 `belt_top_z`（误差 `< 0.5 mm`） |
| 显存炸了或推理掉到 200 ms 以上 | 双专家缓存设成了 `cuda` 或卡被别的进程占了 | 改成 `--expert-cache-device cpu`，保证推理卡独占 |

---

## 六、如果真机上效果不够理想，怎么微调

因为当前权重 100% 是仿真数据训的，真机灯光反光、塑料袋摩擦、真实布料垂感不一样，零样本直接上效果大概率会有折扣。建议在真机上用遥操作采 **50–100 条**真实成功轨迹，在对应主力权重上做低学习率 LoRA 微调：

- 采数据保持 `30 Hz`、同样三路相机分辨率和 14 维顺序。
- 展衣轨迹必须留 **完整落平尾段**（落带后留约 1 s），不要提前截断。
- 所有入库轨迹先用 `ur3_fk_guard.py` 离线扫一遍，确保全程清隙 **≥ 12 mm**，不然训练示范比线上护栏还低，上线会疯狂触发急刹。
- 微调超参：`r=64, alpha=64`，学习率 `5e-6 ~ 1e-5`，训 `500–1000` 步（单张 L40/4090 约 1 小时），保持原 `dataset_stats.json` 不变。
- 如果 `Visual Jev-2B` 在真机灯光下分类有误，采 100–200 张真机主视截图标一下重新微调 LoRA 即可（约 15 分钟）。
