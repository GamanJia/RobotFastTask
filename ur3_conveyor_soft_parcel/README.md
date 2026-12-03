# `ur3_conveyor_soft_parcel` — 双臂 UR3 软质两面快递袋（真 3D Volume FEM 软体）传送带翻面场景与数据集

本目录为完全独立自包含的 **双面软质快递袋 / 气泡袋（Soft Courier Pouch / Poly-Mailer）** 双臂传送带翻面场景与数据交付包（与硬质六面纸箱场景 `../ur3_conveyor_box_flip/` 及展衣场景 `../20261109__ur3_conveyor_handoff__lijia/` 完全隔离、零互改，且工作站硬件、传送带坐标、3 路训练相机外参/内参、`home_pose.json` 与 14D `state/action` 格式 100% 对齐）。

---

## 1. 核心特性与真实软体物理

1. **真实 3D Volume FEM 软体仿真（零作弊、零刚体伪装、零运动学吸附）**：
   - 基于 **Isaac Sim 6.1 / PhysX 5.4** 原生 `DeformableObjectCfg` + `PhysxDeformableBodyPropertiesCfg` + `PhysxDeformableBodyMaterialCfg`；
   - 每款快递袋资产均包含预四面体化水密 `UsdGeom.TetMesh`（`351` 节点、`960` 正体积 Kuhn 四面体，`sim_mesh`）与重心坐标绑定的 `2,542` 顶点褶皱 PBR 渲染网格（`vis_mesh`），具备真实的夹爪挤压凹陷、重力悬垂形变与落地无弹跳软着陆（实测活跃翻面峰值 RMS 形变均值 **`52.38 mm`**）；
   - 严格通过 **3/3 纯 14D 动作开环回放校验**（`--mode transport --replay-actions`，零专家、零位姿观测，`0.24° / 0.70° / 3.61°` 全部稳停传送带）。

2. **100% 两面软质快递袋资产库（`10 seen + 2 unseen`，全部通过正反面 QR 核验）**：
   - **仅正面（`+Z`）**印有清晰可扫的高对比度白色热敏面单（条形码 + 二维码 + 路由编码，**`12/12`** 通过 `cv2.QRCodeDetector` 解码）；
   - **背面（`-Z`）**为纯色光面塑料/气泡袋（**`0/12`** 误检）；
   - 仅存在两种物理稳定态：**`ALREADY_UP`**（面单朝上直通）与 **`FACE_DOWN_FLIP`**（背面朝上需双臂翻面），在 `t=0` 入料帧 `main (640×480)` 画面下 **100% 视觉因果可观，零多模态歧义**。

3. **面向软体的重力悬垂双臂交接专家（`src/soft_parcel_expert.py`）**：
   - `ALREADY_UP`：双臂严格静止保持 `home_pose` 录制 `3.80 s`（`115` 帧），教会策略“面单已在顶面绝不出手”；
   - `FACE_DOWN_FLIP`：左臂以零间隙闭形捏合（`2 mm`）抓起袋体 `-0.16*Lx` 端并平滑抬升转体 `Rz(-yaw + 90°) + Ry(-45°)`，利用重力使软袋自然垂直下垂且面单朝 `-Y_w`；右臂在自身 `+X` 侧待机无干涉，动态重锁软袋悬垂下半部质心后以 `14.0 cm` 宽口平夹软袋薄厚面（`4.5 cm → 6 mm`），左臂先张口后退离，右臂纯 `wrist_3` 滚转 `Rx(-108°)` 远离前臂并平放至传送带中心（`place_x=0.00, place_y=0.355`），再经“先张口至 `13.0 cm` + 电梯抬升保净空 + 横向抽离 + 垂直抬离 + 回 `home_pose`”并严格保留 `1.0 s`（`30` 帧）静态停泊尾段；
   - 离线 3D CAD 碰撞与连续 IK 验证（`tests/test_kinematics_and_soft_planner.py`）：**`288/288`** 规划通过，交接双爪最小 3D 间距 **`72.2 mm`**，放袋指尖距皮带净空 **`18.6 mm`**，全集 **`0`** IK 失败。

---

## 2. 验收核心指标汇总（全部实测核验）

| 验收维度 | 指标 | 实测验收值 |
| --- | --- | --- |
| **LeRobot v2.1 训练集** | `datasets/lerobot_soft_parcel_600/` | **`600` 条** clean（`100% seen`），**`115,787` 帧** @ 30 Hz，14D `state/action` + 逐帧 `subgoal_prompt` + 统一 `task` |
| **动作分布（精准配比）** | `ALREADY_UP` / `FACE_DOWN_FLIP` | **`120` 条 (20.0%)** / **`480` 条 (80.0%)**；10 款 `seen` 软袋均衡覆盖 `57–62` 条/款 |
| **流畅度与软体精度** | 活跃翻面时长 / 空闲占比 / 末态面单倾角 / 峰值 FEM 形变 | 均值 **`6.049 s`**（P95 `6.30 s`）/ 空闲占比 **`2.98%`**（去尾段）/ 均值倾角 **`0.73°`**（最大 `5.04° < 6.0°`）/ 峰值形变均值 **`52.38 mm`** |
| **运动学安全** | 全集 IK 失败 / 最大关节速度 / 空中交接通过率 | **`0`** IK 失败 / `3.20 rad/s` / **`600/600` (100%)** 真实空中双臂交接 |
| **Visual Jev 高层标注集** | `jev_dataset/jev_annotations.jsonl` | **`2,240` 条**结构化标注（`600` SOFT_PARCEL `entry` + `80` EMPTY `entry` + `600` `verify_pos` + `960` `verify_neg`），无损 PNG 三视角，**`0`** 缺图 |
| **双任务工作站对齐** | `jev_dataset/camera_alignment_report.json` | 与展衣/硬盒场景主相机内参、外参、传送带坐标 `[0.0, 0.37, 0.92]` **`exact_match = true`**（零偏移） |
| **锁死独立评测面板** | `eval_panels/dev_seen_20` & `blind_unseen_16` | `dev_seen_20`（seeds `9000..9019`）：参考专家 **`12/20`** clean（`4/4 ALREADY_UP`）；`blind_unseen_16`（seeds `9500..9515`，2 款 unseen）：参考专家 **`14/16 (87.5%)`** clean（`4/4 ALREADY_UP` + `10/12 FACE_DOWN_FLIP`，末态 `0.18°–0.76°`） |
| **视频流完整性** | `ffmpeg -v error -xerror` | LeRobot **`1,800/1,800`** + 评测与四画面演示 **`148/148`** = **`1,948/1,948` (0 损坏)** |
| **开环 14D 回放抽检** | `runs/qa_open_loop_replay/` | **`3/3` PASS**（`poly_black_m 0.24°`、`bubble_kraft_m 0.70°`、`poly_white_m 3.61°`，均稳停皮带） |
| **防泄露零重叠审计** | `datasets/qa_verification_report.json` | **`zero_leakage_pass = true`**（`train` / `jev` / `dev_seen` / `blind_unseen` 种子 **0 重叠**，训练集与 Jev 中 **0** `unseen` 资产） |

---

## 3. 12 款软质快递袋资产清单（`configs/pouch_catalog.json`）

| 划分 | `pouch_id` | 名称 | 尺寸 `Lx × Ly × Lz` (mm) | 训练集 clean 分布 (`up + down = tot`) |
| --- | --- | --- | --- | --- |
| `seen` | `poly_white_m` | 白色鼓肚塑料快递袋 (中) | `185 × 120 × 48` | `11 + 49 = 60` |
| `seen` | `poly_black_m` | 炭黑电商软包 (中) | `190 × 122 × 52` | `12 + 49 = 61` |
| `seen` | `poly_blue_m` | 宝蓝物流快递袋 (中) | `180 × 118 × 46` | `13 + 49 = 62` |
| `seen` | `poly_yellow_s` | 亮黄加厚快递袋 (小) | `162 × 112 × 44` | `12 + 49 = 61` |
| `seen` | `poly_pink_s` | 玫红时尚软包 (小) | `158 × 108 × 42` | `12 + 48 = 60` |
| `seen` | `poly_grey_l` | 银灰加宽服袋 (大) | `204 × 124 × 50` | `12 + 45 = 57` |
| `seen` | `bubble_kraft_m` | 牛皮纸气泡袋 (中) | `192 × 120 × 42` | `12 + 49 = 61` |
| `seen` | `bubble_white_flat` | 白色扁平气泡袋 (中) | `190 × 118 × 40` | `12 + 46 = 58` |
| `seen` | `poly_teal_m` | 湖蓝防潮快递袋 (中) | `176 × 116 × 46` | `12 + 48 = 60` |
| `seen` | `poly_white_plump` | 白色饱满厚软包 (厚) | `178 × 118 × 56` | `12 + 48 = 60` |
| `unseen` | `unseen_orange_poly` | 亮橙电商软袋 (盲测) | `188 × 119 × 48` | 仅 `blind_unseen_16`（`0` 训练） |
| `unseen` | `unseen_lavender_bubble` | 淡紫加厚气泡袋 (盲测) | `182 × 116 × 44` | 仅 `blind_unseen_16`（`0` 训练） |

---

## 4. 目录结构

```text
ur3_conveyor_soft_parcel/
├── README.md                                  # 本交付说明文档
├── env.sh                                     # 本地路径与 Isaac Sim 6.1 环境变量
├── scripts/run_worker.sh                      # 持久化 GPU 采集 worker 启动器
├── configs/
│   ├── home_pose.json                         # 双臂停泊位姿（与硬盒场景完全一致）
│   ├── scene_layout.json                      # 4 m 绿色传送带与工位相机布局
│   └── pouch_catalog.json                     # 12 款 3D FEM 软袋资产元数据与 QR 校验
├── assets/
│   ├── conveyor/tabletop_conveyor_4m_w0p38m_h0p1m.usdc
│   └── pouches/                               # 12 款 TetMesh + 褶皱 VisMesh USD 与图集
│       └── catalog_soft_pouches.png           # 12 款正反面总览图
├── src/
│   ├── build_soft_pouches.py                  # 生成 12 款 3D FEM 软袋资产与 QR 校验
│   ├── soft_parcel_expert.py                  # 视觉因果 2 态重力悬垂双臂翻面专家
│   ├── soft_parcel_env.py                     # Isaac Sim 6.1 Volume FEM 仿真与持久化采集引擎
│   ├── build_collection_manifests.py          # 防泄露训练/备份/评测清单生成器
│   ├── label_and_filter.py                    # 严格质检过滤脚本
│   ├── export_lerobot.py                      # LeRobot v2.1 导出（含 subgoal_prompt + task）
│   ├── build_jev_dataset.py                   # Visual Jev 结构化标注与三视角 PNG 打包
│   ├── verify_delivery.py                     # LeRobot 回读 + ffmpeg -xerror + 防泄露审计
│   └── make_demo_video.py                     # 四画面演示视频与 8 帧关键帧拼接条生成
├── tests/
│   └── test_kinematics_and_soft_planner.py    # CPU 离线 288 规划 CAD 净空与 15 Hz IK 测试
├── manifests/                                 # train_600 / backup / dev_seen_20 / blind_unseen_16 / seed_audit
├── datasets/
│   ├── lerobot_soft_parcel_600/               # 最终交付 LeRobot v2.1 数据集（600 eps, 115,787 frames）
│   └── qa_verification_report.json            # 全套自动化验收报告（overall_pass: true）
├── jev_dataset/
│   ├── jev_annotations.jsonl                  # 2,240 条 Visual Jev 训练标注（含 80 条 EMPTY）
│   ├── stats.json                             # 标注统计
│   ├── camera_alignment_report.json           # 与展衣/硬盒场景主相机严格一致确认报告
│   ├── frames/                                # 600 条轨迹的无损三视角关键帧 PNG
│   └── empty_belt/                            # 80 帧空皮带（覆盖 0.07 m / 0.14 m home_pose）
├── eval_panels/
│   ├── dev_seen_20 -> ../runs/dataset_v1/dev_seen_20
│   ├── blind_unseen_16 -> ../runs/dataset_v1/blind_unseen_16
│   ├── dev_seen_20_audit/ & blind_unseen_16_audit/
│   ├── demo_seen_already_up.{mp4,png}         # 4 画面演示 + 8 帧关键帧（seen 直通）
│   ├── demo_seen_flip_black.{mp4,png}         # 4 画面演示 + 8 帧关键帧（seen 黑袋翻面）
│   ├── demo_unseen_orange_flip.{mp4,png}      # 4 画面演示 + 8 帧关键帧（unseen 橙袋翻面）
│   └── demo_unseen_lavender_flip.{mp4,png}    # 4 画面演示 + 8 帧关键帧（unseen 淡紫气泡袋翻面）
└── runs/
    ├── dataset_v1/                            # 原始采集轨迹、质检表与 exact-600 清单
    └── qa_open_loop_replay/                   # 3 款软袋纯 14D 开环回放验证结果
```

---

## 5. 快速复现与验收命令

```bash
ROOT=/data1/zw/robotics/llj/ur3_conveyor_soft_parcel
PI_PY=/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/.venvs/pi05_train/bin/python

# 1. CPU 离线运动学、3D CAD 净空与连续 15 Hz IK 测试
source "$ROOT/env.sh" && "$SOFT_ISAAC_PY" "$ROOT/tests/test_kinematics_and_soft_planner.py"

# 2. 全套交付自检（LeRobot v2.1 pyav 回读 + 1,800 MP4 ffmpeg -xerror + Visual Jev + 防泄露审计）
HF_HOME="$ROOT/.cache/hf" HF_LEROBOT_HOME="$ROOT/.cache/hf/lerobot" \
  "$PI_PY" "$ROOT/src/verify_delivery.py" \
  --lerobot-dir "$ROOT/datasets/lerobot_soft_parcel_600" \
  --repo-id local/ur3_conveyor_soft_parcel_600 \
  --jev-dir "$ROOT/jev_dataset" \
  --dev-seen-manifest "$ROOT/manifests/dev_seen_20.json" \
  --blind-unseen-manifest "$ROOT/manifests/blind_unseen_16.json" \
  --catalog "$ROOT/configs/pouch_catalog.json" \
  --out-report "$ROOT/datasets/qa_verification_report.json"
```
