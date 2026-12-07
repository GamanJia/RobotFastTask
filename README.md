# UR3 双臂传送带三任务模型交接包

这个仓库只留给真机部署人员用，不包含训练代码、仿真环境和数据集。里面放了三样东西：

1. 56 MB 的视觉路由模型（`models/visual_jev_2b_v21/`）以及各任务推理必需的 `config.yaml`、`dataset_stats.json` 和校验码。
2. 最小推理服务和安全护栏脚本（`inference/`），拉下来权重就能把服务跑起来。
3. 上机操作和标定说明（见 [DEPLOY_GUIDE.md](DEPLOY_GUIDE.md)）。

大权重（每个 8.4–9.8 GB）超出 GitHub 单文件限制，放在 HuggingFace 仓库：
`https://huggingface.co/datasets/GamanJia/FastTask`

---

## 一、系统怎么配合工作

整套控制分两层，通过本机 Unix Socket 通信，和机械臂控制程序进程隔离：

- **上层视觉判断（Visual Jev-2B v2.1）**：只在物体刚进入传送带作业区时调用一次（约 75 ms），判断来料是空带、衣物、软袋还是硬盒；如果是衣物再判断短袖/长袖，如果是软袋判断面单是不是已经朝上。展衣后半段（4.5 s 以后）会间歇看一眼决定是否早停。
- **下层动作生成（ImageWAM + 3D-FK 安全护栏）**：接三路相机（主视 + 双腕）和 14 维当前关节状态，一次吐出未来 48 帧（30 Hz）的绝对关节与夹爪目标；所有发给机械臂的指令都必须先过 `ur3_fk_guard.py` 做带面清隙保护。

---

## 二、需要用到哪些模型文件

小权重和配置已经在本仓库的 `models/` 下，大 `.pt` 权重和 `subgoal_lut`（44 MB，预计算好的指令向量）在 HuggingFace 上：

| 任务 | 推荐模型文件 | 体积 | 说明 |
| :--- | :--- | :---: | :--- |
| 视觉路由（必选） | `models/visual_jev_2b_v21/` | 56 MB | 已在本仓库里，基于 `Qwen/Qwen3.5-2B` 的 LoRA |
| 软袋翻面（主力） | `models/soft_parcel/soft_v14_anchored241_s1500.pt` | 9.8 GB | 纯原生策略，不依赖外挂补丁；启动时加 `IMAGEWAM_FLOW_MODE=zero` |
| 软袋翻面（备选） | `models/soft_parcel/soup_soft_v12_s1500_50_s2000_50.pt` | 8.4 GB | 默认参数直接跑，不用设环境变量 |
| 软袋翻面（低波动） | `models/soft_parcel/soup_soft_v11_s2000_50_s2500_50.pt` | 8.4 GB | 单轮波动最小，需配 `roll=8°` 和 `supported_release` |
| 展衣短袖（主力） | `models/cloth/cloth_short_r30_s1500.pt` | 9.8 GB | 与下面长袖模型组成双专家，按首帧视觉结果切换 |
| 展衣长袖（主力） | `models/cloth/cloth_long_r29_3way.pt` | 8.4 GB | 两轮实测最稳、清隙最高 |
| 展衣长袖（备选） | `models/cloth/cloth_long_r39_unified_s1000.pt` | 9.8 GB | 验证集长袖覆盖更高，可做对比 |
| 硬盒翻面 | `models/hard_parcel/hard_parcel_champ.pt` | 8.4 GB | 冻结生产权重 |

除上述任务权重外，还需要按官方渠道准备 3 个公开基础模型，放到 `models/pretrained/` 下（或通过环境变量指定路径）：
- `Qwen/Qwen3.5-2B`（给 Visual Jev-2B 做底座）
- `FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors` 和 `flux2_ae/ae.safetensors`（给 ImageWAM 做底座）

所有权重的完整 SHA-256 在 [models/SHA256SUMS.txt](models/SHA256SUMS.txt)。

---

## 三、仿真闭环实测情况（含一次性盲测）

下面数据全部来自 L40 显卡上真实挂钟异步延迟（`--measured-request-delay`）下的仿真闭环实测，未做筛选。盲测集只在锁版后跑过一次，直接报真实结果：

| 任务 | 锁定主力模型 | 验证集 | 一次性盲测（未见材质/初态） | 安全与延迟 |
| :--- | :--- | :--- | :--- | :--- |
| 软袋翻面 | `soft_v14_anchored241_s1500.pt` | 3 轮 60 集 **46/60 (76.7%)**<br>单轮 `17, 17, 12 / 20`（塑料袋 75%，气泡袋 58%） | **10/16 (62.5%)**<br>未见紫气泡袋 `4/7`，正面 `4/4`（另 1 例已翻到 0.48° 但超判定区） | 全程 0 碰撞、0 越界<br>最低清隙 `11.9–12.4 mm`<br>推理 `55 ms`，请求中位 `93–95 ms` |
| 展衣展平 | `cloth_short_r30_s1500.pt` + `cloth_long_r29_3way.pt` | 2 轮 28 集 **56.2%**<br>两轮 `56.3% / 56.1%`（换 `r39` 长袖单轮 56.2%、长袖 58.1%） | **44.9%**<br>短袖 `52.7%`（1/6 达 70%），长袖 `37.2%` | 全程 0 安全中止<br>最低清隙 `9.5–10.1 mm`<br>推理 `79–84 ms` |
| 硬盒翻面 | `hard_parcel_champ.pt` | 10/20 (50.0%) | **11/16 (68.8%)** | 0 截断，最低清隙 `9.6 mm` |
| 视觉路由 | `visual_jev_2b_v21` | 任务路由 100%，袖长 14/14，软袋正反 100% | 软袋盲测 16/16 (100%) | 单次约 `75 ms` |

说清现状：
- **安全性和速度已经比较稳**：软袋和展衣在所有锁定测试（包括这次盲测）里都是零碰撞、零安全中止，L40 推理 55–84 ms，跟得上 30 Hz 异步块控制。
- **离无人值守全自动还有距离**：这些权重完全是在 Isaac Sim 仿真里训的。软袋对未见材质能做到 62.5%，展衣对未见复杂折叠（尤其是长袖）掉点比较明显（37.2%）。真机上建议先拿这套把标定、通信和低速安全链路跑通，再按 [DEPLOY_GUIDE.md](DEPLOY_GUIDE.md) 采 50–100 条真机数据做一轮小样本微调。

---

## 四、怎么快速跑起来

建议配一张 L40 或 RTX 4090（显存 ≥ 24 GB；如果要把三任务和视觉大脑同时常驻在一张卡上，需要 48 GB）。

### 1. 准备依赖与上游 ImageWAM

按 `ImageWAM` 和 `flux2` 官方环境装好 PyTorch / CUDA，克隆到 `third_party/` 下并打上本仓库的补丁：

```bash
git clone https://github.com/GamanJia/RobotFastTask.git
cd RobotFastTask

# 克隆上游 ImageWAM 与 flux2 到 third_party/ 后，应用 UR3 推理补丁
git -C third_party/ImageWAM apply "$(pwd)/patches/imagewam_ur3_extensions.patch"
```

### 2. 下载大权重并校验

```bash
pip install -U huggingface_hub
bash inference/download_models.sh         # 下载全部；只跑单个任务可传 soft / cloth / hard
```

再把 `Qwen3.5-2B`、`FLUX.2-klein-base-4B`、`flux2_ae` 放到 `models/pretrained/` 下（或者在环境变量里指 `FLUX2_MODEL_PATH`、`FLUX2_AE_PATH`、`FLUX2_SRC_PATH`）。

### 3. 启动推理服务

先起视觉大脑（Visual Jev-2B v2.1）：

```bash
python3 -u inference/jev_policy_server.py \
  --lora-dir models/visual_jev_2b_v21 \
  --base-model-override models/pretrained/Qwen3.5-2B \
  --socket /tmp/ur3_jev.sock
```

再起对应任务的策略服务（软袋 / 硬盒用 `ur3_multitask_mot_server.py`，展衣双专家用 `ur3_jev_adaptive_cloth_server.py`）。具体启动参数、Socket 协议、机械臂标定和分级试跑步骤请直接看 [DEPLOY_GUIDE.md](DEPLOY_GUIDE.md)。

---

## 五、仓库结构

```text
RobotFastTask/
├── README.md                              # 本文件
├── DEPLOY_GUIDE.md                        # 真机标定、启动参数、Socket 接口、试跑清单与排错
├── models/
│   ├── SHA256SUMS.txt                     # 所有大权重与统计文件的校验码
│   ├── visual_jev_2b_v21/                 # 视觉大脑 LoRA（56 MB，已包含）
│   ├── soft_parcel/                       # dataset_stats.json + config.yaml（.pt 由脚本下载）
│   ├── cloth/                             # dataset_stats.json + config.yaml（.pt 由脚本下载）
│   └── hard_parcel/                       # dataset_stats.json + config.yaml（.pt 由脚本下载）
├── inference/
│   ├── download_models.sh                 # 从 HuggingFace 拉取大权重并校验 SHA-256
│   ├── jev_policy_server.py               # 视觉大脑服务
│   ├── ur3_multitask_mot_server.py        # 软袋 / 硬盒 / 多任务策略服务（含流模式控制）
│   ├── ur3_jev_adaptive_cloth_server.py   # 展衣双专家策略服务
│   ├── ur3_fk_guard.py                    # UR3 + AG-105-145 3D-FK 清隙护栏
│   ├── ur3_fk_clearance_cache.npz         # 机械臂与夹爪凸包网格
│   ├── workstation_daemon.py              # 三任务调度与 Socket 调用参考
│   └── ...                                # CUDA Graph 与批量 FK 辅助模块
└── patches/
    └── imagewam_ur3_extensions.patch      # 上游 ImageWAM 扩展补丁
```
