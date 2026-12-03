# UR3 双臂流水线「高层 Visual Jev + 底层双专家 ImageWAM」模型侧验真与就绪报告

**日期**：2026-11-30 | **负责方**：实验 / 模型侧  
**底层锁定模型**：仅保留 **`ImageWAM`（`FLUX.2-klein-base-4B`）**（`π0.5` 已冻结为历史基线，不再投入算力）

---

## 一、核心结论一览（全部实卡实测）

1. **高层视觉大脑 `Visual Jev` 已打通三域（空皮带 / 展衣 / 快递）全 7 题并完成 `0.8B` 与 `2B` 双规格实测**：
   - 主力 **`Jev-Vision-0.8B-LoRA`**（`1.96 GiB` 显存，预分词 + 单 ViT 共享 + `torch.compile` **3 题并发 `35.37 ms`**，较原始串行 `280.3 ms` 提速 **`7.92×`**）：全 7 题留出集 Macro **`96.17%`**，其中空带/展衣/快递顶层路由 **`100.0% (550/550)`**、快递入料 5 分类 **`95.0% (19/20)`**、空中亮面 3 分类 **`100.0% (11/11)`**、二维码朝上判停 **`100.0% (67/67)`**。
   - 高精备选 **`Jev-Vision-2B-LoRA`**（`4.48 GiB` 显存，3 题并发 **`57.64 ms`**）：全 7 题 Macro **`96.41%`**，展衣闭环衣型识别 **`28/28 (100%)`**；专精展衣 `2B-LoRA` 在 `ImageWAM` `Dev-14` 上默认 `0.50` 阈值即可做到 **`14/14 (100%)`**（未平 `P(YES) ≤ 0.121` vs 已平 `≥ 0.609`，间隔 `+0.488`）。
2. **重要工程避坑实证（OpenCV QR 不能作为主相机强制 `AND` 门控）**：
   - 在快递 `dev_seen_20` 落地验收帧（`640×480` 斜俯视角）上实测，OpenCV `QRCodeDetector` 检出率为 **`0/20 (0%)`**（斜视像素畸变过小），而 **`Visual Jev-2B-LoRA` 检出 `20/20 (100%)`**。因此线上判停必须以 `Visual Jev` 为主，OpenCV 仅保留作可选 `OR` 辅助（或仅跑在近景腕部相机上）。
3. **底层多任务执行服务 `Task-Routed MoT-ImageWAM` 实卡验真通过**：
   - 共享 `FLUX.2-AE` 挂载 2 套完整 MoT 专家 + 全部 **16 条展衣/快递离线 Qwen3-4B 子指令向量表**（`0 GB` 在线文本编码器显存、`0 ms` 查表），实测峰值显存 **`17.60 GiB`**（A40 仍余 `28.4 GiB`，可与 `Visual Jev` 及 Isaac Sim 单卡同驻），实测跨任务切换额外耗时 **`0 ms`**（同任务 `173.7 ms` vs 切任务 `171.7 ms`）。
4. **展衣底层正式定案 + 二次快抛实证复盘**：
   - 展衣底层锁定 **`ImageWAM Phase-2 冠军（soup_B2s2000_50_S12_50.pt）`**：26 场景总均分 **`59.70%`**、严格一次性盲测 `blind12` **`60.22%`**（反超 3D 真值特权专家 `52.13%` 达 **`+8.09%`**）、双爪附着 **`25/26 (96.2%)`**、安全中止 **`0/26`**、放下即止耗时 **`4.61 s`**。
   - 针对 `V_belt_roi`（纯皮带 ROI `[0,196,640,420]`，`4.28 ms`，在 28 条 `Dev-14` 闭环上 **`Spearman ρ = 0.8916`**、`ImageWAM Dev-14` **`14/14 = 100%`**）驱动的分层二次快抛，实测 3 轮消融（`s500` / `notail_s250` / `notail_s500@1.25×`）证明：在旧基准严格 `8.0 s` 策略截断窗内，Pass-1 放衣回位后仅余 `2.67 s` 且衣物已随 `0.05 m/s` 皮带向下游漂移，慢速高净空二次抛会撞上 `8.0 s` 悬空截断、提速至 `1.25×` 则在左臂满伸段触发 `6.0–7.46 mm` 清隙擦线（`Dev-14` 为 `53%–55.8%` 且有 `2–4` 例中止），均不及单程 `0` 中止冠军。因此展衣正式交付锁死单程冠军，Pass-2 保留为后续放宽时间窗产线的可选模块。
5. **数据资产与相机对齐已彻底规范（零泄露、零破坏）**：
   - 建成规范衣物目录 [data/canonical_cloth_v1/](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/data/canonical_cloth_v1/DATASET_CARD.md)（含 26 场景种子 + 顶点 SHA-256 防泄露注册表与校验 CLI、`4,651` 帧无作弊 `jev_cloth_keyframes_v1`）；实证展衣与快递主相机位姿 `[0.0, 0.8, 1.48] -> [0.0, 0.3, 1.02]`、`640×480` 与绿皮带像素带 `y=190..408` **100% 像素级一致**。

---

## 二、高层 `Visual Jev` 实卡性能与精度对照（`0.8B` vs `2B`）

### 2.1 单张 A40（BF16，Triton `flash-linear-attention` + 单次 ViT 共享特征，`448×224` ROI）

| 指标 | `Jev-Vision-0.8B`（主力高速） | `Jev-Vision-2B`（高精推荐） |
|---|---:|---:|
| 底座与权重体积 | `IntelligenceLab/Jev-Vision-0.8B` (`1.6 GB`) | `IntelligenceLab/Jev-Vision-2B` (`4.2 GB`) |
| 加载 / 峰值显存 | **`1.62 / 1.96 GiB`** | `4.12 / 4.48 GiB` |
| 原始串行 3 题延迟（无加速核 `640×480`） | `280.3 ms` | — |
| 端到端 3 题共享 ViT（含 Python 预处理） | `67.9 ms` | `77.0 ms` |
| 预分词 + 共享 ViT GPU 延迟（Eager） | `47.47 ms`（单题 `47.76 ms`，多题增量 `0 ms`） | `66.20 ms`（单题 `56.07 ms`） |
| **预分词 + 共享 ViT + `torch.compile` 3 题总延迟** | **`35.37 ms`**（提速 `7.92×`） | **`57.64 ms`** |

### 2.2 三域联合微调（空带 `80` 帧 + 展衣 `4,651` 帧 + 快递 `train_600` 已完成 `295` 条，`19,267` 训练 QA / `2,049` 验证 QA）

> 严格零泄露：验证集使用展衣留出种子集（`0/26` 隔离）+ 空带留出 `16` 帧 + 快递 `dev_seen_20`；**零触碰** 展衣 `blind12` 与快递 `blind_unseen_16`。

| 决策题（固定选项顺序 + 温度校准） | 验证题数 `n` | `0.8B-DualTask` (best s450) | `2B-DualTask` (best s600) | 校准后 ECE (`2B`) |
|---|---:|---:|---:|---:|
| **`Q1_route`**（`EMPTY / CLOTH / PARCEL`） | `550` | **`100.00%`** | **`100.00%`** | `0.0000` |
| **`Q2_cloth_garment`**（`SHORT / LONG`） | `467` | `97.43%` | **`98.50%`** | `0.0068` |
| **`Q2_cloth_subgoal`**（`PASS1 / PASS2 / DONE`） | `467` | `90.36%` | **`90.79%`** | `0.0301` |
| **`Q3_cloth_flat_done`**（`YES / NO`） | `467` | `90.36%` | **`90.58%`** | `0.0293` |
| **`Q2_parcel_stage1`**（入料 5 分类：`UP/FRONT/LEFT/RIGHT/OCCLUDED`） | `20` | **`95.00%` (19/20)** | **`95.00%` (19/20)** | `0.0762` |
| **`Q2_parcel_stage2`**（空中亮面 3 分类：`FRONT/UP/BOTTOM`） | `11` | **`100.00%` (11/11)** | **`100.00%` (11/11)** | `0.0000` |
| **`Q3_parcel_qr_up`**（二维码朝上 `YES / NO`） | `67` | **`100.00%` (67/67)** | **`100.00%` (67/67)** | `0.0007` |
| **全 7 题 Macro 准确率** | **`2,049`** | **`96.17%`** | **`96.41%`** | — |
| **展衣闭环 `Dev-14` 衣型路由（28 条实录）** | `28` | `27/28 (96.4%)` | **`28/28 (100.0%)`** | — |

**选型建议**：由于 `Visual Jev` 仅在入料、亮面停顿、落地验收 2–3 个事件节点触发（对 `90 Hz` 实时控制环增加 **`0 ms`** 延迟），且单卡 A40（`46 GiB`）显存充裕，推荐 **线上主力直接采用 `Jev-Vision-2B-LoRA`（`57.6 ms`, `4.48 GiB`, 精度与边界裕量最优）**，边缘低显存部署可无缝切换 **`Jev-Vision-0.8B-LoRA`（`35.4 ms`, `1.96 GiB`）**。

---

## 三、已落地代码、权重与产物索引

- **规范衣物数据集与防泄露工具**：
  - [DATASET_CARD.md](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/data/canonical_cloth_v1/DATASET_CARD.md)
  - [excluded_26_anti_leakage.json](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/data/canonical_cloth_v1/excluded_26_anti_leakage.json) / [verify_anti_leakage.py](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/data/canonical_cloth_v1/verify_anti_leakage.py)
  - [camera_and_scene_alignment.json](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/data/canonical_cloth_v1/camera_and_scene_alignment.json)
  - [jev_cloth_keyframes_v1/summary.json](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/data/canonical_cloth_v1/jev_cloth_keyframes_v1/summary.json)（`4,651` 帧，已通过 `0/26` 校验）
- **高层视觉判决模型与主控状态机**：
  - 统一三域权重（`2B` / `0.8B`）：[jev_2b_dual_task_lora_v1/best_lora/](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/visual_jev_20261130/jev_2b_dual_task_lora_v1/best_lora/jev_calibration.json) | [jev_0p8b_dual_task_lora_v1/best_lora/](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/visual_jev_20261130/jev_0p8b_dual_task_lora_v1/best_lora/jev_calibration.json)
  - 极速纯皮带展衣门控（`4.28 ms`）：[flatness_gate_v2_belt_roi/best_gate.pt](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/ur3_cov65_20261127/flatness_gate_v2_belt_roi/train_and_dev14_audit.json)
  - 训练/转换/联调脚本：[train_visual_jev_lora.py](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/visual_jev_20261130/train_visual_jev_lora.py)、[build_jev_parcel_keyframes_v2.py](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/visual_jev_20261130/build_jev_parcel_keyframes_v2.py)、[workstation_daemon.py](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/visual_jev_20261130/workstation_daemon.py)
  - 延迟与端到端联调记录：[jev_gpu_only_and_compile_bench.json](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/visual_jev_20261130/jev_gpu_only_and_compile_bench.json)、[dual_task_e2e_verification.json](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/visual_jev_20261130/dual_task_e2e_verification.json)
- **底层 `Task-Routed MoT-ImageWAM` 与快递训练就绪配置**：
  - 双任务推理服务端：[ur3_multitask_mot_server.py](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/imagewam_20261127/ur3_multitask_mot_server.py)
  - 16 条离线子指令向量表：[dual_task_subgoal_lut_manifest.json](file:///data2/llj_imagewam_20261127/caches/ur3_qwen3_cache_4b/dual_task_subgoal_lut_manifest.json)
  - 快递 `ImageWAM` Hydra 配置：[ur3_conveyor_parcel_v2.yaml](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/imagewam_20261127/configs/data/ur3_conveyor_parcel_v2.yaml)、[ur3_parcel_v2_flux2_klein_4b_imagewam.yaml](file:///data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/imagewam_20261127/configs/task/ur3_parcel_v2_flux2_klein_4b_imagewam.yaml)（已软链至 `third_party/ImageWAM/configs/`）

---

## 四、待造数据 AI 完成 `dataset_v2` 后的即刻接入步骤

截至 `06:16Z`，造数据 AI 在 GPU 0 的 `ur3_conveyor_box_flip/runs/dataset_v2/train_600` 已采集 **`440 / 600`** 条（`dev_seen_20`、`blind_unseen_16`、`empty_belt` 均已就绪），待其完成剩余 `~160` 条并导出 `_exported_lerobot` 后，即可按以下 3 步一键落地闭环：

1. **刷新全量 600 条 `Visual Jev-2B / 0.8B` 联合权重**（~15 分钟，冲击 `Q2_parcel_stage1` `98%+`）：
   - 运行 `build_jev_parcel_keyframes_v2.py` 扫全量 `train_600` -> 复跑 `train_visual_jev_lora.py`。
2. **训练底层 `Parcel ImageWAM` 专家**（双卡 GPU 1 + GPU 2 约 ~2 小时，`task=ur3_parcel_v2_flux2_klein_4b_imagewam`，自动使用独立的快递 14D `z-score` 归一化表与 16 条离线子指令表，与展衣 `Cloth` 专家 100% 零负迁移）。
3. **接入快递闭环仿真评测与混流双任务联调**：
   - 在 `ur3_conveyor_box_flip/src/box_flip_env.py` 补齐 `--policy-socket` 实时策略接口（待造数据 AI 退出后无冲突合入），依次验证 `dev_seen_20` 与严格一次性 `blind_unseen_16`，最后挂载 `workstation_daemon.py` 录制「展衣 + 快递混流」四宫格交付视频。
