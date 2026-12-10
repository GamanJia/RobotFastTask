# UR3 双臂传送带三任务模型交接包（2026-12-10 V3 最新版）

本仓库专供真机部署工程师使用，不包含训练代码、仿真环境和数据集。仓库内包含：

1. **56 MB 最新视觉大脑 LoRA**（`models/visual_jev_2b_v22/`）以及全部任务推理必需的便携 `config.yaml`、`dataset_stats.json` 和校验码（`models/SHA256SUMS.txt`）。
2. **最小推理服务 + V3 闭环控制器 + 3D-FK 安全护栏**（`inference/`），下载大权重即可直接起服上机。
3. **详细真机标定、启动参数与对接说明**（见 [DEPLOY_GUIDE.md](DEPLOY_GUIDE.md)）。

大权重（每个 8.4–9.8 GB）超出 GitHub 单文件限制，同步存放在 HuggingFace 仓库：
`https://huggingface.co/datasets/GamanJia/FastTask`（国内可配 `HF_ENDPOINT=https://hf-mirror.com` 直连高速下载）。

---

## 一、系统怎么配合工作

整套系统分两层，通过本机 Unix Domain Socket 通信，与真机机械臂控制进程完全隔离：

- **上层视觉大脑（Visual Jev-2B v2.2）**：
  - 物体刚进入传送带作业区时调用一次（约 60–75 ms），完成四分类路由 `Q1_route`：`EMPTY`（空带）/ `CLOTH`（衣物展平）/ `PARCEL`（薄硬盒）/ `SOFT_PARCEL`（薄软包）；
  - 若为薄快递，同步判定正反面（`Q2_thin_box_stage1` / `Q2_soft_parcel_stage1`）：面单已在上方输出 `ALREADY_UP`（双臂免触碰直接放行），面单在下方输出 `FACE_DOWN_FLIP`（触发对应赛道翻面策略），并在翻面完成后调用 `Q3` 视觉复核面单朝上；
  - 对原有衣物展平任务（`Q1`、`Q2_cloth_garment`、`Q2_cloth_subgoal`、`Q3_cloth_flat_done`）**零退化完整保留**。
- **下层动作生成（ImageWAM + V3 异步护栏控制器）**：
  - 接收三路 RGB 图像（`main` 640×480 + `wrist_left` / `wrist_right` 320×240）与 14 维本体状态（双臂 6 关节弧度 + 左右夹爪米制开度），一次输出未来 48 帧（30 Hz）绝对位置动作块；
  - 推荐直接调用封装好的 `inference/v3_thin_parcel_controller.py`（内置异步块余弦拼缝、纯本体感知释放状态机、软包近边防掉带护栏、3D-FK 带面净空护栏与 `2.30 rad/s` 硬限速）。

---

## 二、最新有效模型清单（2026-12-10）

小权重与配置已在仓库 `models/` 下，大 `.pt` 权重和合并后的 `subgoal_lut/`（包含 V3 薄快递 + 展衣全部预计算指令向量）在 HuggingFace 上：

| 任务 | 推荐模型文件 | 体积 | 说明 |
| :--- | :--- | :---: | :--- |
| **视觉大脑（必选）** | `models/visual_jev_2b_v22/` | 56 MB | 已内置在本仓库，基于 `Qwen/Qwen3.5-2B` 的增量 LoRA，盲集 **100%** |
| **V3 薄软包翻面（最新主力）** | `models/soft_parcel/v3_soft_thin_p35k_step3500.pt` | 9.8 GB | 衣服软包视频 15 翻页轨迹；默认流模式 `num_steps=3`，无需额外环境变量 |
| **V3 薄硬盒翻面（最新主力）** | `models/hard_parcel/v3_hard_thin_step2000.pt` | 9.8 GB | 薄硬纸盒视频 14 支点翻转轨迹；默认流模式 `num_steps=3` |
| **展衣短袖（主力）** | `models/cloth/cloth_short_r30_s1500.pt` | 9.8 GB | 与下方长袖模型组成双专家，由 Visual Jev v2.2 首帧自动切换 |
| **展衣长袖（主力）** | `models/cloth/cloth_long_r29_3way.pt` | 8.4 GB | 两轮实测最稳、带面净空最高 |
| **展衣长袖（备选）** | `models/cloth/cloth_long_r39_unified_s1000.pt` | 9.8 GB | 验证集长袖覆盖更高，可按需切换对比 |

除上述任务权重外，需按官方渠道准备 3 个公开基础模型放到 `models/pretrained/`（或用环境变量指定）：
- `Qwen/Qwen3.5-2B`（`visual_jev_2b_v22` 底座）
- `FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors` 与 `flux2_ae/ae.safetensors`（ImageWAM 底座）

所有大权重、统计文件及 LoRA 权重的 SHA-256 校验码见 [models/SHA256SUMS.txt](models/SHA256SUMS.txt)。

---

## 三、仿真闭环实测指标（含严格一次性盲测）

以下全部为真实挂钟异步延迟下的纯几何物理闭环实测，盲测集在模型锁定后**仅执行一次**，如实汇报全部结果：

| 任务 | 锁定主力模型 | 开发验证集 (`dev_seen_20`) | 一次性盲测 (`blind_unseen_16`) | 安全与延迟 |
| :--- | :--- | :--- | :--- | :--- |
| **Visual Jev-2B v2.2** | `visual_jev_2b_v22/` | 薄快递 6 项全 **100.0%**；衣物 `cloth_preserved=True` | 离线盲集 **208/208 (100.0%)**；在线闭环路由/分流/Q3 全 **100%** | 单次 ~60–75 ms，`ECE=0.0000` |
| **V3 薄软包翻面** | `v3_soft_thin_p35k_step3500.pt` | **18/20 (90.0%)** 通过<br>**20/20 (100%)** 安全，最小净空 `19.9 mm` | **10/16 (62.5%)** 通过（**11/16 = 68.8%** 翻正）<br>**14/16** 安全，正面 `4/4` 零接触放行 | 0 触带碰撞，最小净空 `20.8 mm`<br>L40 ~138 ms / A40 ~239 ms |
| **V3 薄硬盒翻面** | `v3_hard_thin_step2000.pt` | **17/20 (85.0%)** 通过（19/20 翻正）<br>**20/20 (100%)** 安全，最小净空 `14.5 mm` | **11/16 (68.8%)** 通过（**12/16 = 75.0%** 翻正）<br>**15/16** 安全，正面 `4/4` 零接触放行 | 0 触带碰撞，最小净空 `14.5 mm`<br>A40 ~251–265 ms（建议真机用 L40/4090 压到 `<150 ms`） |
| **展衣展平（保留）** | `cloth_short_r30` + `cloth_long_r29_3way` | 2 轮 28 集 **56.2%** | **44.9%**（短袖 `52.7%`，长袖 `37.2%`） | 0 安全中止，最低净空 `9.5–10.1 mm` |

---

## 四、5 分钟快速上手

建议单卡 L40 / RTX 4090（显存 ≥ 24 GB；若把视觉大脑 + 软包 + 硬盒同卡常驻，建议 48 GB）。

### 1. 克隆仓库并安装上游依赖

```bash
git clone https://github.com/GamanJia/RobotFastTask.git
cd RobotFastTask

# 克隆上游 ImageWAM 与 flux2 到 third_party/ 后，打上 UR3 推理补丁
git -C third_party/ImageWAM apply "$(pwd)/patches/imagewam_ur3_extensions.patch"
```

### 2. 下载最新大权重并自动校验 SHA-256

```bash
pip install -U huggingface_hub hf_transfer

# 国内免代理高速下载（全部三任务；也可传 soft / hard / cloth 只下单个任务）
HF_ENDPOINT=https://hf-mirror.com HF_HUB_ENABLE_HF_TRANSFER=1 \
  bash inference/download_models.sh
```

随后把公开底座 `Qwen3.5-2B`、`FLUX.2-klein-base-4B`、`flux2_ae` 放到 `models/pretrained/`（或用 `FLUX2_MODEL_PATH` / `FLUX2_AE_PATH` / `FLUX2_SRC_PATH` 环境变量指定）。

### 3. 启动推理服务（V3 薄软包 + 薄硬盒）

**终端 1：启动视觉大脑 Visual Jev-2B v2.2（所有任务共用）**

```bash
python3 -u inference/jev_policy_server.py \
  --lora-dir models/visual_jev_2b_v22 \
  --base-model-override models/pretrained/Qwen3.5-2B \
  --socket /tmp/ur3_jev.sock
```

**终端 2：启动 V3 薄软包 + 薄硬盒双赛道策略服务（直接复用内置 `registry_v3_thin_parcel.json`）**

```bash
python3 -u inference/ur3_multitask_mot_server.py \
  --registry-json inference/registry_v3_thin_parcel.json \
  --lut-manifest models/subgoal_lut/dual_task_subgoal_lut_manifest.json \
  --default-task soft \
  --num-steps 3 \
  --socket /tmp/ur3_v3_parcel.sock
```

> 展衣双专家启动命令、真机 30 Hz 闭环调用 `V3ThinParcelController` 代码示例、机械臂标定与安全分级试跑清单，请直接查看 [DEPLOY_GUIDE.md](DEPLOY_GUIDE.md)。

---

## 五、仓库结构

```text
RobotFastTask/
├── README.md                                  # 本文件
├── DEPLOY_GUIDE.md                            # 真机标定、启动参数、Socket/控制器对接与排错
├── models/
│   ├── SHA256SUMS.txt                         # 全部最新大权重、统计文件与 LoRA 校验码
│   ├── visual_jev_2b_v22/                     # 最新视觉大脑 LoRA（56 MB，已内置）
│   ├── soft_parcel/                           # V3 薄软包 config.yaml + dataset_stats.json（.pt 由脚本拉取）
│   ├── hard_parcel/                           # V3 薄硬盒 config.yaml + dataset_stats.json（.pt 由脚本拉取）
│   └── cloth/                                 # 展衣双专家 config.yaml + dataset_stats.json（.pt 由脚本拉取）
├── inference/
│   ├── download_models.sh                     # 从 HF GamanJia/FastTask 拉取最新权重并校验 SHA-256
│   ├── jev_policy_server.py                   # Visual Jev-2B v2.2 视觉路由与复核服务
│   ├── ur3_multitask_mot_server.py            # V3 薄软包 / 薄硬盒多任务策略服务
│   ├── registry_v3_thin_parcel.json           # V3 软/硬双赛道即用注册表
│   ├── v3_thin_parcel_controller.py           # 锁定版 V3 30 Hz 异步闭环控制器（含带边/净空护栏与限速）
│   ├── ur3_jev_adaptive_cloth_server.py       # 展衣双专家策略服务
│   ├── ur3_fk_guard.py                        # UR3 + AG-105-145 3D-FK 清隙护栏
│   ├── ur3_fk_clearance_cache.npz             # 机械臂与夹爪凸包网格
│   └── workstation_daemon.py                  # 三任务工作站调度参考
└── patches/
    └── imagewam_ur3_extensions.patch          # 上游 ImageWAM 扩展补丁
```
