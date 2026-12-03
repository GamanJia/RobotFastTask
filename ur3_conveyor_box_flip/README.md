# UR3 双臂传送带快递盒二维码翻面仿真场景 (`ur3_conveyor_box_flip` v2)

面向双臂流水线操作、视觉因果模仿学习（π0.5 / ImageWAM / GR00T / ACT / Diffusion Policy）以及高层视觉路由/裁判模型（**Visual Jev**）的 **Isaac Sim 6.1** 物理仿真场景与全套大规模数据生成管线。

全部代码、配置、12 款盒型 USD 资产、缓存、日志、独立评测面板、**600 集 LeRobot v2.1 数据集**与 **2,600 条 Visual Jev 结构化标注集**均严格隔离存放在 `/data1/zw/robotics/llj/ur3_conveyor_box_flip/` 目录内，零改动原有展衣工作站目录。

---

## 1. v2 核心升级亮点（零透视作弊 + 高速连续动作）

1. **100% 视觉因果可观两阶段状态机（`src/box_flip_expert.py`）**：
   - 彻底消除 `t=0` 盲区真值泄露，严格依据入料触发时刻 `t_trigger`（`x ≈ -0.32 m`）的真实 `main`（`640×480`）相机法向夹角（`≤ 58°`）+ 投影可见像素校验做 3 路分支：
     - **`ALREADY_UP`**（`n_qr_z > 0.85`）：双臂全程静止于 `home_pose`（`3.80 s` / `115 帧`），教会策略“面单已朝上则绝不出手”。
     - **`VISIBLE_SIDE`**（`VISIBLE_SIDE_LEFT / FRONT / RIGHT`）：主相机入料即清晰可见，直接执行高速单阶段双臂 90° 翻转（均耗时 `4.93 s`）。
     - **`OCCLUDED`**（`bottom` 底面或背向/擦边盲侧面）：**铁律不变性**——从 `t=0` 到空中稳定呈现位 `t_reveal`（`0.20 s` 悬停亮面），左右臂轨迹 **100% 仅由无标签外轮廓几何唯一决定**（实测 32 组盲面重标定误差 **`0.0e+00`**），绝不泄露任何隐藏面信息；仅在 `t_reveal` 亮面后再由右臂分化为 `HANDOFF_FLIP_FROM_FRONT`、`HANDOFF_ALREADY_UP`、`HANDOFF_FLIP_FROM_BOTTOM` 或 `HANDOFF_FLIP_FROM_SIDE`。
2. **流畅高速连续轨迹（消除 v1 停顿与慢动作）**：
   - 将 v1 的 14 段 `smoothstep` 启停合并为 9 段 $C^2$ 梯形 S 曲线 + 3D 二次贝塞尔弧 + 6D $C^1$ Hermite 连续衔接，取消初始空等，升级 AG-105-145 夹爪速度至 `3.2 rad/s`（指尖 `5.0 rad/s`）。
   - 实测主动翻面均耗时由 v1 的 **`~9.4 s` 降至 `5.78 s`**（含空中亮面停顿），有效动作段空闲帧比例由 **`31.4%` 骤降至 `1.91%`**。
3. **放下即止 + 1.0 s 静态停泊尾段**：
   - 精确记录落稳松手时间戳 `t_place_done_s`，右臂退回 `home_pose` 后固定保留 **`1.0 s`（30 帧）** 干净静态尾段即结束；全量 600 集最终面单法向倾角均值仅 **`0.006°`**（最大 `0.02°`，远严于 `< 3.0°` 门禁）。
4. **P0 展衣/快递双任务工作站对齐与空皮带补全**：
   - [jev_dataset/camera_alignment_report.json](jev_dataset/camera_alignment_report.json) 验证 `ur3_conveyor_box_flip` 与 `ur3_conveyor_handoff` 主相机（`/World/Cameras/D435i`）内外参、世界位姿 `[0.0, 0.80, 1.48]`、注视点 `[0.0, 0.30, 1.02]` 与传送带 `[0.0, 0.37, 0.92]` **逐位完全一致**（`exact_match_with_clothes_scene = true`）。
   - 渲染 80 组无缝空皮带三视角样本（40 组展衣 `0.07 m` + 40 组快递 `0.14 m` `home_pose`，带光照微扰）并入 Visual Jev 的 `EMPTY` 类别。

---

## 2. 交付目录总览

```text
ur3_conveyor_box_flip/
├── README.md                                  # 本交付说明文档
├── env.sh                                     # 100% 隔离缓存/日志的环境脚本
├── configs/
│   ├── scene_layout.json                      # 双臂、4 m 传送带与 D435i 主相机布局（与展衣场景同构）
│   ├── home_pose.json                         # 双臂初始位姿（14D 状态对齐）
│   └── box_catalog.json                       # 12 款快递盒资产元数据（10 seen + 2 unseen）
├── assets/                                    # 传送带与 12 款单面二维码纸箱 USD / 贴图
├── manifests/                                 # 确定性采集清单与 seed_audit.json（零重叠锁死）
│   ├── train_600.json / train_backup_120.json
│   ├── dev_seen_20.json / blind_unseen_16.json
│   └── seed_audit.json
├── datasets/
│   ├── lerobot_box_flip_600/                  # ★ LeRobot v2.1 训练集（600 集，114,566 帧，1.3 GB）
│   └── qa_verification_report.json            # ★ 全量 QA、ffmpeg -xerror、流畅度与零泄露总审计报告
├── jev_dataset/                               # ★ Visual Jev 高层训练标注集（2,600 条，687 MB）
│   ├── jev_annotations.jsonl                  # entry (PARCEL+EMPTY) / reveal / verify (pos+neg)
│   ├── stats.json
│   ├── camera_alignment_report.json           # P0 展衣/快递主相机内外参逐位对齐验证
│   ├── empty_belt/                            # 80 组空皮带三视角原图 + 独立 jsonl
│   └── frames/                                # 600 集无损 PNG 关键帧三元组（main / wrist_left / wrist_right）
├── eval_panels/                               # ★ 锁死独立评测面板（严禁混入训练集）
│   ├── dev_seen_20_verified.json              # 10 seen 盒型 × 20 全新种子（20/20 clean）
│   ├── blind_unseen_16_verified.json          # 2 unseen 盒型 × 16 全新种子（16/16 clean）
│   ├── demo_dev_seen_blue_side_quad.mp4       # 四视角演示视频 & 8 帧长图
│   └── demo_blind_unseen_terracotta_bottom_quad.mp4
├── src/
│   ├── box_flip_expert.py                     # v2 视觉因果两阶段快速连续专家策略
│   ├── box_flip_env.py                        # 预加载 12 盒地下停泊池 + 30 Hz 同步渲染高吞吐引擎
│   ├── build_collection_manifests.py          # 防泄露分层清单与分片生成器
│   ├── label_and_filter.py                    # 严格物理/IK/投影门禁审计与 1.0 s 尾段裁切
│   ├── export_lerobot.py                      # LeRobot v2.1（含逐帧 subgoal_prompt + 统一 task）导出
│   ├── build_jev_dataset.py                   # Visual Jev 关键帧与结构化 jsonl 汇总器
│   ├── render_empty_belt.py                   # P0 空皮带渲染 + 双场景相机对齐校验脚本
│   ├── verify_delivery.py                     # LeRobot 回读、ffmpeg -xerror、流畅度与零泄露总检验
│   └── make_demo_video.py                     # 四视角拼图视频与关键帧长图工具
├── scripts/
│   ├── run_episode.sh                         # 单集运行/回放入口
│   └── run_worker.sh                          # 独立 Kit 缓存多卡/多进程常驻采集入口
└── tests/
    └── test_kinematics_and_planner.py         # 盲态零泄密 + 576 组合 3D CAD 防碰撞 + 14 路连续 IK 测试
```

---

## 3. 12 款快递盒资产（10 Seen + 2 Unseen）

全部 12 款盒子均经 `cv2.QRCodeDetector` 逐面核验：`12/12` 的局部 `+Z` 面可准确解码二维码，其余 `60/60` 面零误检。

| `box_id` | 分组 | 描述 | 尺寸 `Lx × Ly × Lz` (cm) | 质量 (kg) | `train_600` 集数 |
| --- | --- | --- | --- | ---: | ---: |
| `kraft_std_m` | seen | 标准瓦楞快递箱 (中) | `15.5 × 11.2 × 8.2` | 0.24 | 62 |
| `kraft_cube_s` | seen | 正方牛皮纸盒 (小) | `10.5 × 10.2 × 9.5` | 0.20 | 63 |
| `white_mailer_flat` | seen | 白色扁平数码盒 | `16.5 × 11.0 × 5.6` | 0.18 | 62 |
| `yellow_parcel_m` | seen | 鹅黄电商快递盒 | `14.5 × 10.5 × 7.8` | 0.22 | 63 |
| `kraft_long_slim` | seen | 细长瓦楞快递盒 | `18.5 × 9.6 × 7.2` | 0.23 | 61 |
| `dark_kraft_tall` | seen | 深棕偏高纸箱 | `11.8 × 10.8 × 10.6` | 0.28 | 49 |
| `blue_ecom_m` | seen | 蓝灰电商包装盒 | `15.0 × 11.4 × 6.8` | 0.21 | 59 |
| `charcoal_premium` | seen | 炭黑精品快递盒 | `14.0 × 10.0 × 6.4` | 0.25 | 62 |
| `kraft_mini_s` | seen | 迷你瓦楞小盒 | `11.2 × 8.8 × 6.2` | 0.15 | 63 |
| `cream_boutique_m` | seen | 米白精品纸箱 | `16.0 × 11.6 × 8.8` | 0.26 | 56 |
| `unseen_terracotta_m` | **unseen** | 砖红瓦楞箱 (仅盲测) | `17.2 × 10.4 × 7.4` | 0.24 | **0**（盲测 8） |
| `unseen_mint_flat` | **unseen** | 浅绿扁平邮盒 (仅盲测) | `13.2 × 11.6 × 5.8` | 0.19 | **0**（盲测 8） |

---

## 4. 数据集规模、Schema 与验收结果汇总

### 4.1 LeRobot v2.1 训练集（`datasets/lerobot_box_flip_600/`）
- **总体规模**：**`600`** 条 `clean` 轨迹（`577` 主采 + `23` 同桶 seen 替补，原始物理采集通过率 **`96.2%`**），共 **`114,566` 帧 @ 30 fps**（`1.3 GB`）。
- **Schema（与原 UR3 双臂工作站 100% 兼容并扩展逐帧子目标指令）**：
  - `observation.state`：`float32 (14,)`（左臂 6 关节 + 左爪宽 m，右臂 6 关节 + 右爪宽 m）
  - `action`：`float32 (14,)`（对应 14D 指令）
  - `subgoal_prompt`：`string (1,)`（逐帧当前阶段视觉因果子指令）
  - `task`：`"flip the express box on the conveyor belt so the QR code label faces upward"`
  - `observation.images.{main (480×640), wrist_left (240×320), wrist_right (240×320)} @ 30 fps`
- **严格分层配比**：
  - `ALREADY_UP`：**`90`** 条（`15.0%`，均耗时 `3.80 s`）
  - `VISIBLE_SIDE`：**`210`** 条（`35.0%`，精确 **`70` LEFT / `70` FRONT / `70` RIGHT**，均耗时 `4.93 s`）
  - `OCCLUDED_REVEAL`：**`300`** 条（`50.0%`，精确 **`150` bottom + `150` occluded_side**，均耗时 `6.37 s`；二阶段分布：`150 HANDOFF_FLIP_FROM_FRONT`、`88 HANDOFF_ALREADY_UP`、`62 HANDOFF_FLIP_FROM_BOTTOM`）

### 4.2 Visual Jev 高层标注集（`jev_dataset/jev_annotations.jsonl`）
共 **`2,600`** 条结构化标注（`0` 缺图，全部配备 `main / wrist_left / wrist_right` 无损 PNG 原图）：
- **`entry`（680 条）**：`PARCEL` 600 条（`ALREADY_UP=90`, `VISIBLE_SIDE_LEFT/FRONT/RIGHT=70/70/70`, `OCCLUDED_REVEAL=300`）+ `EMPTY` 80 条（`clothes_home_0p07m=40`, `parcel_home_0p14m=40`）。
- **`reveal`（300 条，仅 `OCCLUDED`）**：`HANDOFF_FLIP_FROM_FRONT=150`, `HANDOFF_ALREADY_UP=88`, `HANDOFF_FLIP_FROM_BOTTOM=62`。
- **`verify`（1,620 条）**：正样本 **`600`** 条（放稳松手后 `0.30 s` + `ALREADY_UP`）；负样本 **`1,020`** 条（入料未朝上 `510` + 翻转中途 `510`）。

### 4.3 独立评测面板 & 全项交付自检（全部 PASS）

| 验收项 | 实测结果 | 门禁要求 | 状态 |
| --- | --- | --- | --- |
| 离线盲态不变性（`test_kinematics_and_planner.py`） | 32/32 盲面重标定误差 **`0.0e+00`**，100% 亮面可区分 | 0 隐藏面泄露 | **PASS** |
| 离线 3D CAD 碰撞与净空（576 组合） | 576/576 通过；最小指尖间距 **`27.2 mm`**，最小皮带净空 **`16.0 mm`** | 指尖 ≥ 20 mm，皮带 ≥ 12 mm | **PASS** |
| 离线连续 IK 推演（14 路全分支） | 14/14 通过，**0 IK 失败** | 0 IK 失败 | **PASS** |
| `train_600` 最终面单倾角 / 流畅度 | 均值 **`0.006°`**（最大 `0.02°`），均耗时 `5.78 s`，有效空闲帧 **`1.91%`** | `< 3.0°`，高速连贯 | **PASS** |
| 独立评测 `dev_seen_20`（10 seen 新种子） | **`20 / 20`（100%）clean**，均值 `0.006°`（最大 `0.01°`），0 IK 失败 | 独立零泄露 | **PASS** |
| 独立盲测 `blind_unseen_16`（2 unseen 盒型） | **`16 / 16`（100%）clean**，均值 `0.005°`（最大 `0.01°`），0 IK 失败 | 独立零泄露 | **PASS** |
| 14D 动作开环物理回放抽检（3 路典型分支） | **`3 / 3`（100%）PASS**，最终倾角 **`0.00°–0.01°`**，0 漂移 | 开环复现成功 | **PASS** |
| 全量 `ffmpeg -v error -xerror` 视频流检验 | LeRobot **`1,800 / 1,800`** + Eval **`144 / 144`**（0 损坏） | 0 损坏流 | **PASS** |
| 防泄露总审计（`qa_verification_report.json`） | `train/Jev` 与 `dev_seen_20/blind_unseen_16` **0 种子重叠**、**0 unseen 混入** | 0 重叠 / 0 混入 | **PASS** |

---

## 5. 常用命令速查

```bash
# 1. 离线运动学、3D CAD 碰撞与盲态零泄密测试（纯 CPU）
source ur3_conveyor_box_flip/env.sh
PYTHONPATH="$UR3_SCENE_RUNTIME:$BOX_PROJ/src" "$BOX_ISAAC_PY" ur3_conveyor_box_flip/tests/test_kinematics_and_planner.py

# 2. 验证已导出的 LeRobot v2.1 数据集与全量 QA
PI_PY="$BOX_WORKSPACE_ROOT/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/.venvs/pi05_train/bin/python"
HF_HOME="$BOX_PROJ/.cache/hf" HF_LEROBOT_HOME="$BOX_PROJ/.cache/lerobot" \
"$PI_PY" ur3_conveyor_box_flip/src/verify_delivery.py \
  --lerobot-dir ur3_conveyor_box_flip/datasets/lerobot_box_flip_600 \
  --jev-dir ur3_conveyor_box_flip/jev_dataset \
  --dev-seen-manifest ur3_conveyor_box_flip/eval_panels/dev_seen_20_verified.json \
  --blind-unseen-manifest ur3_conveyor_box_flip/eval_panels/blind_unseen_16_verified.json \
  --catalog ur3_conveyor_box_flip/configs/box_catalog.json \
  --out-report ur3_conveyor_box_flip/datasets/qa_verification_report.json

# 3. 使用 LeRobotDataset（推荐 video_backend="pyav"）读取训练数据
"$PI_PY" -c '
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/ur3_conveyor_box_flip_600", root="ur3_conveyor_box_flip/datasets/lerobot_box_flip_600", video_backend="pyav")
print(ds.num_episodes, len(ds), ds[0]["observation.state"].shape, ds[0]["subgoal_prompt"])
'
```
