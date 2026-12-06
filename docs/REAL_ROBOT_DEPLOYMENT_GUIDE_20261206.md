# UR3 双臂运动传送带三任务工作站 — 真机操作部署手册（2026-12-06 交接版）

> **交接版本**：`2026-12-06`（Final Handoff）  
> **适用对象**：真机实操工程师、机械臂集成与调试人员  
> **系统架构**：高层视觉事件大脑 **`Visual Jev-2B v2.1`** + 底层任务路由世界模型 **`Task-Routed MoT-ImageWAM (FLUX.2-klein-base-4B)`** + 底层 3D-FK / 90 Hz 网格清隙物理安全护栏（早期 `π₀.₅` 路线已永久退役）。  
> **安全声明**：当前交付权重均在 Isaac Sim 物理仿真中完成 100% 零碰撞闭环验证，但**严禁未经刚体几何标定、低速空载试跑与独立急停验证直接全速无人值守运行**。详见第 4 节强制上机 SOP。

---

## 一、交付模型文件与 SHA-256 校验清单（上机前必校验）

所有生产与备选权重均已落盘至本机工作站 `/data1/zw/robotics/llj/models/`（指向 `/data2/llj_imagewam_20261127/`）并留存远端 `10.242.6.9` 备份。拷贝至真机推理机后，务必执行 `sha256sum` 与下表**逐字核对一致**。

### 1.1 高层视觉大脑（三任务共用）

| 角色 | 本机标准入口（`/data1/zw/robotics/llj/models/...`） | 远端 `10.242.6.9` 路径 | 实测能力与开销 |
| :--- | :--- | :--- | :--- |
| **3 任务视觉大脑**<br>`Visual Jev-2B v2.1` | `models/brain_visual_jev_2b_v21_q1route` | `/data/llj/llj_remote_eval/models/brain_visual_jev_2b_v21_q1route` | Q1 任务路由 `100%`、软袋正反面判别 `100%`、展衣 Q2 袖长分类 `14/14 (100%)`；单次事件推理 `~75 ms` |
| **基座权重目录** | `models/pretrained_base`（`FLUX.2-klein-base-4B`、`Jev-Vision-2B`） | `/data/llj/llj_remote_eval/models/` | 跨机部署时务必检查 `best_lora/adapter_config.json` 与 `jev_calibration.json` 内的 `base_model` 路径 |

### 1.2 底层操作模型与归一化统计（按任务选型）

| 任务与推荐等级 | 本机标准入口（`/data1/zw/robotics/llj/models/...`） | 体积 | SHA-256 完整校验值 | 适用说明 |
| :--- | :--- | :---: | :--- | :--- |
| **软袋翻面 · 主推荐 `#1`**<br>纯原生零外挂 `Soft_V14` | `models/soft_parcel_champ_v14_s1500.pt`<br>→ `/data2/llj_imagewam_20261127/soups_20261206/soft_v14_anchored241_s1500.pt` | `9.78 GiB` | `accf8335542998b98cb79cecf6d3be10d2374c255774e1baf2d2db7adcbcd927` | **纯原生 `76.67%`（`[17, 17, 12]/20`，峰值 `85% × 2`，气泡袋 `58.3%`，`0/60` 碰撞）**；需配合 `patches/soft_v14_flow_mode.patch` 并设 `IMAGEWAM_FLOW_MODE=zero` |
| **软袋翻面 · 零补丁推荐 `#2`**<br>纯原生默认流 `Soft_V12_Soup` | `models/soft_parcel_champ_v12_soup.pt`<br>→ `/data2/llj_imagewam_20261127/soups_20261206/soup_soft_v12_s1500_50_s2000_50.pt` | `8.41 GiB` | `659a720460d3437ddaa2e8a5c8990f12e1f4e7c41acbc2233b2a07f3c3d78806` | **纯原生 `76.67%`（`[17, 16, 13]/20`，塑料袋 `83.3%`，`0/60` 碰撞）**；**无需任何代码补丁**，开箱即用 |
| **软袋翻面 · 低方差备选 `#3`**<br>`Soft_V11_Soup` | `models/soft_parcel_champ_v11_soup.pt`<br>→ `/data2/llj_imagewam_20261127/soups_20261206/soup_soft_v11_s2000_50_s2500_50.pt` | `8.41 GiB` | `57582798da6994713aa7551841d587fae32388099860902bd554807e82a04376` | **最低单轮波动 `76.67%`（`[16, 15, 15]/20`，最差轮仍 `75%`）**；需开启 `--receiver-extra-roll-deg 8 --soft-supported-release` |
| **软袋归一化统计（必配）** | `models/soft_parcel_dataset_stats.json`<br>→ `/data2/llj_imagewam_20261127/soups_20261206/soft_parcel_dataset_stats.json` | `135 KiB` | `d55a721b746af5d266c512c1dc782b52488ec784d6783950c5f80852ac9cbfee` | `Soft_V10 / V11 / V12 / V14` 通用统计文件，严禁与展衣或硬盒混用 |
| **展衣 · 真机最稳主推荐 `#1`**<br>短袖 `R30_s1500` + 长袖 `R29_3way` | 短袖：`models/cloth_short_trackb_r30_s1500.pt`<br>长袖：`models/cloth_long_trackb_r29_3way.pt` | `9.78 GiB`<br>`8.41 GiB` | 短：`d66954c5ee3a620589b6fa67e6eed959ded8a72baedae063f4492e1452d5a4c9`<br>长：`0476fe9360cbb617540abf14c777b9dd223b229b3fad73214a5b83b426543e6b` | L40 真实异步双轮最稳 **`56.23%`（`56.32% / 56.14%`）**、**`0/28` 中止**、最低清隙 **`10.10 mm`**（Gold Timing + `gt_trackb` 护栏） |
| **展衣 · 长袖强化备选 `#1b`**<br>短袖 `R30_s1500` + 长袖 `R39_Unified` | 短袖：`models/cloth_short_trackb_r30_s1500.pt`<br>长袖：`models/cloth_long_r39_unified_s1000.pt` | `9.78 GiB`<br>`9.78 GiB` | 长：`200430cf82acf020043f1da8be28f195c680685b0ce2e1b0471a2edea5a7fe6a` | 同 `gt_trackb` 护栏下 **`56.17%`**，其中**长袖达 `58.06%`**（零中止组历史最高）、`0/14` 中止、`9.42 mm` |
| **展衣 · 高峰值无 `desc12` 备选 `#2`**<br>短袖 `R39_SHORT_Soup` + 长袖 `R39_Unified` | 短袖：`models/cloth_short_champ_r39_soup.pt`<br>长袖：`models/cloth_long_r39_unified_s1000.pt` | `8.41 GiB`<br>`9.78 GiB` | 短：`9c4e1b759098d49e3e3a44dc360d300127b98aaaceae82e9fc26042c5d5d0bc6` | L40 `gt_fk11`（关闭 `desc12`）双轮 `54.76%`（单轮峰值 **`57.26%`、`4/14` 达标**）、`0/28` 中止、`9.26 mm`；A40 标尺下短袖可达 `70.32%` |
| **展衣 · 单模型免换权参考** | `models/cloth_l40_single_champ_r38.pt`（或 `cloth_long_champ_r38dd_s1500.pt`） | `9.78 GiB` | `R38_L40`: `979739a25781096a3d9ffd7a9c8c88158f14275ab429c05a3d6eee5c88dc2285`<br>`R38_DD`: `dfdbbb26834cee90443e0fc5a5a8f76a9cb0b2b3686024e3b9c16de2bdd96389` | 适合真机初期冒烟联调（无需双权重切换）；但 L40 真实异步复验存在 `2/28` 中止风险，上线务必切回双专家 `#1` |
| **展衣归一化统计（必配）** | `models/cloth_dataset_stats.json` | `135 KiB` | `4e47bded68db2b3b8fca7672cd1bc8d620377de23d9916338ba6924a4220cb6c` | `cloth_unified_v1` 统一统计文件 |
| **硬盒快递翻面（冻结生产）** | `models/hard_parcel_champ.pt` + `models/hard_parcel_dataset_stats.json` | `8.41 GiB` | 权重：`cecfcb8d32cdefe7b133d8e60b08cc77eb0e1843962c89f7cc0cfb93590b8575`<br>统计：`4b31b929b27a6f2bd86076c6c6f60e709a8d7834183f5ee698cb69a9a3f1b3ab` | 盲测 `blind_unseen_16 = 11/16 (68.75%)`，`0` 截断，最低清隙 `9.64 mm` |

> **快速校验命令**：
> ```bash
> cd /data1/zw/robotics/llj
> sha256sum -L models/soft_parcel_champ_v14_s1500.pt \
>              models/soft_parcel_champ_v12_soup.pt \
>              models/cloth_short_trackb_r30_s1500.pt \
>              models/cloth_long_trackb_r29_3way.pt \
>              models/cloth_long_r39_unified_s1000.pt \
>              models/hard_parcel_champ.pt \
>              models/*dataset_stats.json
> ```

---

## 二、真机硬件布局、传感器与数据接口规范

真机部署前，需保证物理工作站与策略训练时的坐标系、关节顺序、相机视图及传送带速度一致（允许轻微误差，超过下表容差必须先做真机标定或微调）：

### 2.1 工作站几何与传送带参数（世界坐标系原点在双臂中心桌面下投影）

| 物理部件 | 标称参数（源自 `scene_layout.json` / `ur3_fk_guard.py`） | 真机标定容差要求 |
| :--- | :--- | :--- |
| **双 UR3 基座坐标** | 左臂 `BASE_LEFT = (-0.360, +0.020, +0.932) m`<br>右臂 `BASE_RIGHT = (+0.360, +0.020, +0.932) m`<br>两基座姿态与世界系对齐（单位旋转矩阵） | **必须 ≤ ±1.0 mm**；如实际安装偏移不同，**必须同步修改** `ur3_fk_guard.py` 中 `BASE_LEFT` / `BASE_RIGHT` |
| **传送带平面与尺寸** | 沿 `+X` 方向（从左向右）运动；长度 `4.0 m`，宽度 `0.38 m`（`Y ∈ [0.18, 0.56] m`，中心 `Y = 0.37 m`）；带顶高度 **`belt_top_z = 1.020 m`**（高出桌面 `0.10 m`，高出 UR3 基座 `+88.0 mm`） | **`belt_top_z` 必须 ≤ ±0.5 mm**！护栏全部清隙均相对该平面计算 |
| **传送带线速度** | **`0.05 m/s`**（恒定，沿 `+X` 方向） | 建议控制在 `0.045–0.055 m/s`；若真机变速，需小样本微调 |
| **末端夹爪** | **AG-105-145** 平行二指夹爪，开口行程 **`[0.000, 0.145] m`**（闭合 `0.00 m`，全开 `0.145 m`）；开度-转角映射见 `ur3_fk_guard.py::command_width_to_angle()` | 真机若换装不同指尖/胶垫，**必须重新导出夹爪凸包网格至 `ur3_fk_clearance_cache.npz`** |

### 2.2 14-DoF 本体状态与动作向量协议（30 Hz 控制周期）

模型输入 `obs["state"]` 与输出动作块 `actions`（形状 `(48, 14)`，`float32`，`30 Hz`）采用**绝对目标位置控制**，维度顺序严格固定：

| 索引 | 含义 | 单位 | 典型范围 / 初始待命位（Home Pose） |
| :---: | :--- | :---: | :--- |
| `0–5` | 左 UR3 6 关节：`[shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3]` | `rad` | 包裹 Home：`[0.6606, -1.6588, 0.8682, -0.7802, -1.5708, -0.9101]`（TCP `(-0.26, 0.24, 1.17)`） |
| `6` | 左夹爪目标开口宽度 | `m` | `[0.000, 0.145]`（**包裹待命位 `0.140 m`，展衣待命位 `0.070 m`**） |
| `7–12` | 右 UR3 6 关节：`[shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3]` | `rad` | 包裹 Home：`[1.5139, -1.6588, 0.8682, -0.7802, -1.5708, -0.0569]`（TCP `(+0.26, 0.24, 1.17)`） |
| `13` | 右夹爪目标开口宽度 | `m` | `[0.000, 0.145]`（**包裹待命位 `0.140 m`，展衣待命位 `0.070 m`**） |

### 2.3 三路工业相机布局与图像输入要求（30 Hz RGB `uint8`）

| 相机键名 | 型号与安装位姿 | 采集分辨率 `(W×H)` | 模型预处理方式 |
| :--- | :--- | :---: | :--- |
| `main` | 顶斜俯视 **RealSense D435i**，位于 `(0.0, 0.80, 1.48) m`，朝向 `(0.0, 0.30, 1.02) m` | `640 × 480` RGB | • **Visual Jev-2B**：裁剪传送带 ROI `[0, 112, 640, 432]` → 缩放 `448 × 224`<br>• **ImageWAM**：缩放至 `256 × 192` 作为紧凑拼图上半部 |
| `wrist_left` | 左夹爪底座 **RealSense D405**（随夹爪同步运动） | `320 × 240` RGB | ImageWAM 缩放至 `128 × 96` 拼于左下角 |
| `wrist_right` | 右夹爪底座 **RealSense D405**（随夹爪同步运动） | `320 × 240` RGB | ImageWAM 缩放至 `128 × 96` 拼于右下角 |

> **紧凑三视角拼图**：服务端自动将三路 RGB 拼成 **`288 × 256`（高 × 宽）** 归一化至 `[-1, 1]`（见 `build_compact_288x256_tensor()`）。**注意 RGB 通道顺序**（OpenCV 读取的 BGR 必须先 `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)` 再送入服务！）。

### 2.4 IPC 通信协议（本地真机桥接直接对接）

所有底层执行器通过本机 Unix Domain Socket（`multiprocessing.connection.Client`，`family="AF_UNIX"`）与推理服务解耦通信，无需将机器人控制代码与 PyTorch/Transformers 混装在同一 Python 环境：

1. **高层 Visual Jev-2B 服务**（`jev_policy_server.py`，`authkey=b"ur3-visual-jev"`）：
   - 请求：`{"rgb": main_rgb_480x640_uint8, "questions": ["Q1_route", ...]}`
   - 返回：`{"results": {qkey: {"answer": str, "prob": float, "probs": {...}}}, "wall_ms": float}`
   - 仅在物料入区首帧（`Q1_route` + 衣物 `Q2` 袖长 / 软袋 `Stage-1` 正反面）及展衣 `t ≥ 4.5 s` 早停验收时调用，**不阻塞 30 Hz 控制环**。
2. **底层 MoT-ImageWAM 策略服务**（`ur3_multitask_mot_server.py` / `ur3_jev_adaptive_cloth_server.py`，`authkey=b"ur3-local-policy"`）：
   - 请求：`{"main": rgb, "wrist_left": rgb, "wrist_right": rgb, "state": np.ndarray(14, float32), "task_id": str, "subgoal_id": str}`
   - 返回：`{"actions": np.ndarray(48, 14, float32), "infer_ms": float, ...}`

---

## 三、各任务推荐启动配置与实测时延预算

### 3.1 硬件算力与时延红线

| 推理服务 | 建议显卡 | 显存占用 | 实测单步 GPU 推理 | 端到端异步请求中位数 | 关键要求 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Visual Jev-2B v2.1** | L40 / RTX 4090 / A40 | `~5.3 GiB` | `~75 ms` | `~75 ms` | 事件驱动，仅入料与收尾触发 |
| **软袋 MoT-ImageWAM** (`--soft-full-graph`, `ODE-3`) | **L40 / RTX 4090**（强烈推荐） | `~10.8 GiB` | **`53.8–54.8 ms`** | **`92.6–94.8 ms`** (`~3` 帧) | **P95 延迟务必控制在 `< 135 ms`**；若超过 `145 ms`（跨越 `4→5` 帧抖动悬崖），软袋翻面成功率将明显下滑 |
| **展衣 DualExpert MoT** (`--cloth-full-graph`, CPU 专家缓存) | **L40 / RTX 4090** | `~11.9 GiB` | **`79.0–79.7 ms`** | **`83.4–83.7 ms`** (`~3` 帧) | **务必使用 `--expert-cache-device cpu`**（严禁在 ≤48 GB 卡上用 `cuda` 缓存双权重，否则显存挤压导致 `-5~7 pp` 掉点） |

> **关键运行环境要求**：推理进程必须绑定独立 CPU 核心（`taskset` + `--numa-node`）并关闭后台高占用任务，避免 OS 调度抖动触发软袋延迟悬崖。

### 3.2 任务启动命令参考（经 L40 真实壁钟异步验证）

#### A. 启动高层 Visual Jev-2B v2.1 服务（三任务通用）
```bash
REPO=/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff
"$REPO/.venvs/visual_jev/bin/python" -u "$REPO/experiments/visual_jev_20261130/jev_policy_server.py" \
  --lora-dir /data1/zw/robotics/llj/models/brain_visual_jev_2b_v21_q1route \
  --socket /tmp/ur3_jev_v21.sock
```

#### B. 软质快递袋翻面（推荐配置）
- **方案 `#1`（主推纯原生 `Soft_V14`，需先应用 `patches/soft_v14_flow_mode.patch`）**：
  - 环境变量：`export IMAGEWAM_FLOW_MODE=zero`
  - 权重：`/data1/zw/robotics/llj/models/soft_parcel_champ_v14_s1500.pt`
  - 统计：`/data1/zw/robotics/llj/models/soft_parcel_dataset_stats.json`
  - 推理参数：`--num-steps 3 --exec-steps 8 --seam-frames 3 --soft-full-graph --mesh-guard-mm 12 --measured-mesh-brake --brake-mesh-bounds --brake-recover-from-measured --measured-request-delay`
  - **严禁同时开启的负收益开关**：**禁止开启 `--enable-retry`（深度重抓）**（会中途打断正常翻面，导致 `V14 / V12` 双双掉至 `11/20`）与 **`--belt-latency-lead --visual-pick-correction`**（会额外增加 `~16 ms` 延迟并使成功率掉至 `12/20`）。
- **方案 `#2`（免代码补丁开箱即用 `Soft_V12_Soup`）**：
  - 环境变量：**不设置** `IMAGEWAM_FLOW_MODE`（默认高斯流）
  - 权重：`/data1/zw/robotics/llj/models/soft_parcel_champ_v12_soup.pt`
  - 参数同上（如需进一步压缩至 `~50 ms`，可附加 `--compact-prompt`，3 轮均值 `73.33%`）。
- **方案 `#3`（最低单轮波动备选 `Soft_V11_Soup`）**：
  - 权重：`/data1/zw/robotics/llj/models/soft_parcel_champ_v11_soup.pt`
  - 在方案 `#2` 基础上附加：`--receiver-extra-roll-deg 8 --soft-supported-release`（3 轮 `[16, 15, 15]/20`，单轮下限 `75%`）。

#### C. 柔性衣物展平（推荐配置）
- **方案 `#1`（真机最稳、0/28 中止、`min_clr = 10.10 mm`）**：
  - 短袖权重：`/data1/zw/robotics/llj/models/cloth_short_trackb_r30_s1500.pt`
  - 长袖权重：`/data1/zw/robotics/llj/models/cloth_long_trackb_r29_3way.pt`（或长袖强化版 `/data1/zw/robotics/llj/models/cloth_long_r39_unified_s1000.pt`）
  - 统计：`/data1/zw/robotics/llj/models/cloth_dataset_stats.json`
  - 关键控制参数（**Gold Timing 单段展平 + 双层护栏**）：
    ```text
    --garment-prompt-mode --expert-cache-device cpu --lossless-expert-transfer
    --short-exec 2 --short-seam 5 --short-num-steps 6
    --long-exec 5  --long-seam 8  --long-num-steps 4
    --fast-fk --batch-chunk-fk --fk-guard-mm 10.0
    --max-near-belt-descent-mm 12 --measured-descent-forecast
    --early-stop-threshold 0.85 --early-stop-min-t 4.5
    --cloth-prefill-graph --cloth-vae-graph --cloth-full-graph --measured-request-delay
    ```
- **方案 `#2`（高峰值 / 关闭 `desc12` 变体，适合已标定好低速试跑后的短袖提分测试）**：
  - 短袖权重：`models/cloth_short_champ_r39_soup.pt`，长袖权重：`models/cloth_long_r39_unified_s1000.pt`
  - 将护栏改为 `--fk-guard-mm 11.0` 并移除 `--max-near-belt-descent-mm 12 --measured-descent-forecast`（L40 `0/28` 中止、`min_clr = 9.26 mm`、单轮峰值 `57.26%`、`4/14` 达标）。

#### D. 三任务统一挂载（`ur3_multitask_mot_server.py`）
若单台 48 GB 显卡同时提供三任务 `0 ms` 切换服务，使用 `--sharing-mode shared_ae` 并传入三任务 `registry.json`（参考 `experiments/imagewam_20261127/verify_tri_task_workstation.py`）；注意若同时挂载 3 份独立 `MoT` 分支 + `Visual Jev-2B`，总显存约 `32–34 GiB`，请确保显卡空闲显存 `≥ 36 GiB`。

---

## 四、真机上机前强制核查与分级试跑 SOP（不可跳过）

### 阶段 0：机械与电气安全前提（断电 / 低速示教模式）
- [ ] 独立硬件急停拍钮（双臂安全控制器级硬断电）就位，操作员全程手置急停附近。
- [ ] UR3 控制器安全配置启用关节力矩限幅与外部碰撞保护（建议首跑设保守力矩阈值）。
- [ ] 传送带线速度实测校准至 `0.05 ± 0.005 m/s`，带面平整无凸起金属接缝。

### 阶段 1：几何与护栏静态标定（误差必须 `< 1.0 mm`）
- [ ] 用示教器将左右 UR3 末端轻触传送带 4 个标定点，测得真实 `BASE_LEFT`、`BASE_RIGHT` 与 `belt_top_z`，更新 `ur3_fk_guard.py` 及 `BatchedChunkGuard`。
- [ ] 核对真机指尖型号与长度：若与仿真 `AG-105-145` 指尖存在毫米级差异，更新 `ur3_fk_clearance_cache.npz` 中的夹爪网格点云。
- [ ] **空载静态清隙校验**：将左右机械臂移至距带面实测 `15 mm / 12 mm / 10 mm` 三个高度（含全开 `0.145 m` 与闭合 `0.00 m` 两种爪宽），运行 `guard.kinematic_gaps(side, q6, width_m)`，验证计算值与塞尺实测误差 **`< 1.0 mm`**；并确认低于 `12 mm`（软袋）/`10 mm`（展衣）时 `lift_arm_to_clearance()` 能正确上抬指令。
- [ ] 校准夹爪控制映射：`width_m ∈ [0.000, 0.145]` 与真机电动/气动夹爪指令线性误差 `< 2 mm`，且闭合延时 `< 50 ms`。

### 阶段 2：视觉与通信空载联调（机械臂不上电或限速 10%）
- [ ] 验证三路相机实时帧率稳定 `30 Hz`，主视 `640×480`、双腕 `320×240`，**确认通道为 RGB 而非 BGR**。
- [ ] 在主视画面上叠加显示 Jev ROI 框 `[0, 112, 640, 432]`，确认物料进入作业区时完整落于 ROI 内，且顶视光照无强烈反光过曝。
- [ ] 将实际衣物、软袋、硬盒置于静止传送带上，实测 `jev_policy_server.py` 的 `Q1_route`、`Q2` 袖长与软袋 `Stage-1` 正反面判别准确率（应接近 `100%`；若因真实背景/灯光出现误判，先微调 `Visual Jev-2B` 再进阶段 3）。
- [ ] 连续发送 50 次真机三路图像 + 14-DoF 关节状态至策略服务，确认：**输出 `actions.shape == (48, 14)` 全部有限无 `NaN`**、单步延迟达标（Soft `< 95 ms`、Cloth `< 85 ms`）、安全护栏过滤后全部路点清隙 `≥ 10–12 mm`。

### 阶段 3：分级限速闭环试跑（逐级放开，严禁跳级）
1. **30% 速度限幅空跑（无物料）**：验证从 Home 位出发、动作块无缝接缝（`seam_frames`）与异常停机回 Home 逻辑平滑无抖动。
2. **30% → 60% 速度限幅带物料单件测试**：
   - 先测**初始正面软袋**（验证 Visual Jev 正确放行、机械臂保持待命不误抓）；
   - 再测**普通塑料软袋翻面**（Soft_V14 / V12）；
   - 再测**单件短袖展衣**（R30 + R29 `gt_trackb`）；
   - 全程监控实测最低清隙（硬件硬红线 **`7.5 mm`**，低于 `9.0 mm` 立即暂停复查标定）。
3. **100% 标称速度连续试跑**：仅在 60% 速度连续 10 件 `0` 碰撞、`0` 急停、清隙稳定 `≥ 10 mm` 后放开至 100%（传送带 `0.05 m/s`）。

---

## 五、真机小样本域适应微调指南（Sim-to-Real 必看）

由于当前交付权重 100% 训练于 Isaac Sim 仿真渲染与摩擦参数下，若真机首次零样本试跑因**真实光照反光、相机色差、真机布料悬垂刚度或塑料袋表面摩擦系数差异**导致抓空或翻面不彻底，请直接按以下配方进行 **1–2 小时真机小样本 LoRA 微调**（无需从头训练）：

1. **真机遥操作数据采集**：
   - 采集 **`50–100` 条**真机成功轨迹（软袋建议塑料袋与扁平气泡袋均衡覆盖，展衣建议短袖与长袖均保留 **100% 完整尾段 `full_tail=True`**，严禁截断落平尾段）。
   - 严格保持 `30 Hz` 采样、三路相机分辨率（`640×480` + `320×240 × 2`）及 14-DoF 关节顺序，并用 `ur3_fk_guard.py` / `BatchedChunkGuard` 离线审计所有入库轨迹 **100% 全程清隙 `≥ 12.0 mm`**（杜绝「示范低于护栏导致在线急刹」问题）。
2. **低学习率微调配方**（详见 `configs/training_recipes/sprint_20261206/`）：
   - **起点权重**：直接从交付冠军继续微调（软袋从 `soft_parcel_champ_v14_s1500.pt` 或 `v12_soup`；展衣从 `cloth_long_r39_unified_s1000.pt` / `cloth_short_trackb_r30_s1500.pt`）。
   - **推荐超参**：`FLUX.2` LoRA `r=64, alpha=64`，学习率 **`lr = 5e-6 ~ 1.0e-5`**，训练 **`500–1,000` 步**（单张 L40 / 4090 约 `45–90` 分钟）；保留原 `dataset_stats.json` 不变；建议混入 `30–50%` 仿真高清隙锚定数据防止过拟合真机小样本。
3. **高层 Visual Jev-2B 微调（如有需要）**：
   - 仅需采集 `100–200` 张真机主视 ROI 关键帧标注 `Q1/Q2/Q3`，运行 `experiments/visual_jev_20261130/train_visual_jev_lora.py`（约 `15` 分钟）并重新温度校准。

---

## 六、现场常见故障快速排查表

| 现象 | 常见根因 | 排查与处置动作 |
| :--- | :--- | :--- |
| 启动 `jev_policy_server.py` 报 `HFValidationError` / 找不到基座模型 | 跨机拷贝后 `adapter_config.json` 或 `jev_calibration.json` 内 `base_model` 仍指向旧机器绝对路径 | 将两份 JSON 中的 `base_model` 改为本机 `Jev-Vision-2B` 目录，或启动时传 `--base-model-override` |
| 软袋翻面动作明显滞后、抓空或成功率骤降 | 推理延迟抖动超标（P95 `> 145 ms`）或误开了 `--enable-retry` / `--belt-latency-lead` | 检查 `--soft-full-graph` 是否生效（日志应见 `"enabled": true`、`steady_infer_ms ≈ 54 ms`）；绑核运行并关闭所有 retry / lead 开关 |
| 夹爪在距带面 20–30 mm 处提前停顿/闭合、抓不到薄布料 | 误触近带保护或 `belt_top_z` 标高偏高 | 用塞尺复测 `belt_top_z`（误差需 `< 0.5 mm`）；展衣短袖确认使用 `gt_trackb`（`FK10+desc12`）或切换 `gt_fk11`（`FK11` 无 `desc12`） |
| 夹爪动作方向左右反了或姿态突变 | 14-DoF 关节数组顺序错位、夹爪开度单位误传毫米而非米、或 RGB/BGR 通道反了 | 核对索引 `0–5` 左臂、`6` 左爪（米）、`7–12` 右臂、`13` 右爪（米）；核对相机送入为 `uint8 RGB`；核对加载了对应任务的 `dataset_stats.json` |
| GPU 显存 OOM 或推理耗时飙升至 `> 200 ms` | 双专家误设 `--expert-cache-device cuda` 或显卡被其他进程占用 | 强制设 `--expert-cache-device cpu`；确保推理卡独占无其他进程 |
