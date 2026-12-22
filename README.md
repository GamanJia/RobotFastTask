# RobotFastTask：双臂 UR3 视觉路由与统一在线强化学习真机部署包

本项目面向实验室真机部署，完整交付**脱离 Isaac Sim、脱离 OpenUSD 且无需 40 GB ImageWAM-4B** 的轻量化双任务操控系统。系统以**静态桌面手动放料**为首要运行模式，同时完整兼容**移动传送带连续混合流**场景：由 `Visual Jev-2B` 自动识别桌面上的空桌、堆叠衣物、软包快递与硬盒快递及正反面，再由**统一的风险感知在线残差强化学习框架**在真机现场持续试错与单步实时更新，直观呈现从初期动作不稳到多次实机尝试后**衣物展开率与快递翻正分拣成功率同步大幅提升**的完整闭环。

![System Overview](docs/system-overview-architecture.png)

---

## 核心特性

- **零仿真依赖与低显存运行**：剥离全部 `isaacsim`/`omni`/`pxr` 模块与 40 GB 大模型，导出纯数值 UR3+AG-105-145 运动学与 90 Hz 全身 3D-FK 防撞缓存，单张 8 GB 以上显存显卡即可同时运行视觉路由与双任务在线 RL，全栈运行显存低于 **6 GB**。
- **不限桌面颜色的 RGB-D 感知**：采用 30 帧空桌面 CIE-Lab 背景建模替代绿带硬编码；静态桌面零带速下接入 RealSense D435i 彩色对齐深度反投影，精准测量堆叠衣物顶部高度并自动抬升夹爪抓高。
- **双模式真机在线 RL 与安全护栏**：支持 `cold_online` 零先验冷启动演示与 `real_adapt` 先验衰减快速迁移两种无作弊实机模式；单次方差加权更新耗时低于 `0.1 ms`，支持按 `u` 一键无损回滚、人手撤离视觉门控、30 Hz 关节速度/加速度限幅与硬件急停实时轮询。
- **13 项独立自动回归全通过**：仓库自带完整的 CPU 可运行端到端校验套件 `T1` 至 `T13`，全新克隆后无需接通真机即可一键验真。

---

## 算力、硬件与环境要求

| 运行模式 | GPU 与显存要求 | CPU 与内存 | 磁盘空间 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **完整双任务在线 RL 与演示** | 单张 NVIDIA GPU，**显存 >= 8 GB**，推荐 RTX 3060 12 GB / 3080 / 4070 / 4090；实测运行占用 `< 6 GB` | 4 核以上，内存 `>= 16 GB` | `>= 6 GB` | 静态桌面或传送带 `Visual Jev-2B` 自动识别衣物与快递袋 + 在线 RL 全流程演示 |
| **现场 5 分钟 Visual Jev LoRA 刷新** | 单张 NVIDIA GPU，**显存 >= 12 GB**，推荐 16 GB / 24 GB | 4 核以上，内存 `>= 16 GB` | `>= 8 GB` | 首次更换真实木桌、白桌或黑垫及现场灯光时，用约 200 帧实拍图刷新视觉路由 |
| **轻量仅衣物桌面在线 RL** | 单张 GPU **显存 >= 2 GB**，实测 `< 0.6 GB`；亦支持**纯 CPU 运行**，单次推理约 `0.3 s` | 4 核以上，内存 `>= 8 GB` | `>= 1 GB` | 仅需演示堆叠衣物在线 RL，无需加载 `Visual Jev-2B` 路由 |

**真机硬件与系统要求**：

- **操作系统**：Ubuntu 22.04 LTS 或 Ubuntu 20.04 LTS，Python `3.11` 与 CUDA `12.1–12.6`。
- **机械臂与夹爪**：双臂 UR3 机器人，接入以太网 RTDE，默认左臂 `192.168.1.101`、右臂 `192.168.1.102`；配备 AG-105-145 并行夹爪与实时张开宽度反馈。
- **相机**：顶部固定安装 Intel RealSense D435i，USB 3.0 直连工控机，输出 `640×480 @ 30 Hz` RGB 与彩色对齐深度图。
- **工作台**：无需传送带；在普通稳定工作桌面上用美纹纸胶带贴出 `12 cm × 16 cm` 统一放物框，对应世界坐标 `x ∈ [-0.16, -0.04] m, y ∈ [0.28, 0.44] m`。
- **数据要求**：**无需从开发端拷贝任何仿真训练数据集**；工程师只需在真机桌面上按脚本采集 30 帧空桌背景、2 张平铺衣物基准照，以及约 150–270 帧现场实物图跑 5 分钟 Visual Jev LoRA 刷新，无需人工画框标注，详见 [DEPLOY_GUIDE.md](DEPLOY_GUIDE.md) 第一章第 3 节。

---

## 仓库目录与权重清单

本仓库已直接内置全部 **65 MB 定制训练权重与运动学缓存**，体积全部小于 100 MB；仅两份公开 HuggingFace 基座权重通过脚本一键拉取。

```text
RobotFastTask/
├── README.md                                  # 项目总览、算力表与快速上手
├── DEPLOY_GUIDE.md                            # 工程师真机部署、标定、在线 RL 与排障完整手册
├── requirements.txt                           # 完整双任务统一 Python 3.11 依赖
├── requirements_cloth_only.txt                # 轻量仅衣物模式依赖
├── scripts/
│   └── download_pretrained_bases.py           # 一键下载 DINOv2-Small 与 Jev-Vision-2B 基座
├── docs/
│   └── system-overview-architecture.png       # 系统架构总览图
├── deploy/real_robot_online_rl_v1/            # 真机核心部署包，零 Isaac 依赖
│   ├── static_tabletop_rl.py                  # 主入口：静态桌面 Visual Jev 双任务在线 RL 与演示
│   ├── real_mixed_controller.py               # 可选入口：移动传送带连续混合流控制器
│   ├── real_online_rl_server.py               # AF_UNIX 统一在线 RL 策略服务
│   ├── real_online_rl_engine.py               # 单步方差加权残差更新、先验衰减、冷启与回滚
│   ├── real_perception.py                     # CIE-Lab 背景减除、RGB-D 堆叠高度与运动视差感知
│   ├── real_primitives.py                     # 真机 1g 衣物甩铺与软/硬快递纯物理翻正原语
│   ├── real_reward_evaluator.py               # 纯视觉覆盖率、夹爪编码器与边缘截断奖励评估
│   ├── real_robot_adapter.py                  # UR3 RTDE + D435i 硬件适配、双钥匙安全互锁与影子回放
│   ├── gripper_driver.py                      # 单文件 AG-105-145 夹爪硬件接入模板与未接线安全拦截
│   ├── ur3_pure_kinematics.py                 # 脱离 OpenUSD 的数值正逆解与 90 Hz 3D-FK 防撞护栏
│   ├── calibrate_station.py                   # 零位净空自检、带畸变手眼标定、空桌背景与平铺标定
│   ├── collect_and_finetune_jev_real.py       # 200 帧实景采图与 5 分钟 Visual Jev LoRA 刷新
│   ├── plot_real_rl_curve.py                  # 前后期展开率与分拣成功率统计及收敛曲线绘制
│   ├── launch_real_stack.sh                   # 一键拉起 Visual Jev-2B 与在线 RL 双服务
│   ├── run_real_demo.sh                       # 真机所有模式统一命令行入口
│   ├── verify_weights_manifest.py             # 全量权重 SHA-256 完整性校验
│   ├── verify_real_kit_e2e.py                 # T1-T13 端到端独立回归测试套件
│   ├── default_workstation_calib.json         # 标准静态桌面参数模板
│   └── assets/                                # 纯数值运动学与防撞网格缓存
├── src/                                       # 部署包所需的 7 个核心推理与微调模块
├── models/
│   ├── offline/visual_jev_2b_v22/best_lora/   # 已内置：Visual Jev-2B LoRA 权重 56 MB 与温度标定
│   ├── rl/cloth_v9/learning_curve/            # 已内置：冻结衣物主干网络 10 MB
│   ├── rl/parcel_v3/parcel_v3_champion.pt     # 已内置：快递在线残差头 7.3 KB
│   └── pretrained_base/                       # 脚本下载：dinov2-small 85 MB 与 Jev-Vision-2B 4.2 GB
└── runs/unified_bayes_exp/bayes_heads/        # 已内置：衣物在线残差头 4 KB
```

---

## 四步快速上手

完整硬件接线、标定细节、现场交互演示步骤与排障表请务必阅读 **[DEPLOY_GUIDE.md](DEPLOY_GUIDE.md)**。

### 第 1 步：克隆仓库并创建 Python 3.11 虚拟环境

```bash
git clone https://github.com/GamanJia/RobotFastTask.git
cd RobotFastTask

python3.11 -m venv .venvs/fasttask
source .venvs/fasttask/bin/activate

# 按本机 CUDA 版本安装 PyTorch，示例为 CUDA 12.6
pip install --upgrade pip
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 第 2 步：下载两份公开基座模型并跑通 13 项自检

```bash
# 国内网络建议加 --hf-mirror 走镜像加速；若仅跑衣物模式可加 --cloth-only 仅下载 85 MB
python3 scripts/download_pretrained_bases.py --hf-mirror

# 开箱校验全部权重 SHA-256 与 13 项脱离仿真端到端测试
cd deploy/real_robot_online_rl_v1
python3 verify_weights_manifest.py
CUDA_VISIBLE_DEVICES="" python3 verify_real_kit_e2e.py
```

终端输出 `ALL WEIGHTS & ASSETS VERIFIED` 与 `ALL 13 REAL-ROBOT ... PASSED (0 ERRORS)` 即表明软件栈与模型权重 100% 就绪。

### 第 3 步：完成物理工位标定、夹爪接线与 5 分钟现场路由刷新

按 [DEPLOY_GUIDE.md](DEPLOY_GUIDE.md) 第三章填写 `workstation_calib.json`、在桌面上贴出 `12 cm × 16 cm` 放物框，运行 `calibrate_station.py` 完成零位净空自检、手眼外参与空桌面背景建模，并建议用现场相机拍约 200 帧实景图运行 `collect_and_finetune_jev_real.py --train` 刷新真实桌面灯光下的 `Visual Jev-2B` LoRA，最后在单文件 `gripper_driver.py` 填入实验室 AG-105-145 夹爪读写接口并跑 `tabletop-shadow` 零动作影子核验。

### 第 4 步：启动静态桌面 Visual Jev 双任务在线 RL 与演示

```bash
# 终端 1：启动 Visual Jev-2B 视觉路由 + 统一在线 RL 策略服务，总显存低于 6 GB
cd deploy/real_robot_online_rl_v1
JEV_GPU=0 RL_GPU=0 JEV_LORA_DIR=./real_jev_lora/best_lora ./run_real_demo.sh stack

# 终端 2A：启动冷启动在线 RL 现场演示
# 工程师交替放入堆叠衣物或快递袋，撤手按回车，约 25-40 次衣物与 12-20 次快递即可看到明显收敛
# 若要从仿真先验衰减迁移加速适应，将 cold_online 替换为 real_adapt
./run_real_demo.sh tabletop-mixed-adapt cold_online

# 终端 2B：收敛后锁定实机权重进入保守 deploy_lcb 稳定演示
USE_LIVE_HEADS=1 JEV_LORA_DIR=./real_jev_lora/best_lora ./run_real_demo.sh stack
./run_real_demo.sh tabletop-mixed-demo
```

演示中随时输入 `p` 即可在终端打印前期与后期的衣物展开率 `%` 及快递分拣成功率 `%` 对比，并导出双子图学习曲线 `deploy/real_robot_online_rl_v1/live_heads/real_rl_curve.png` 用于大屏展示。

---

## 常用指令速查

| 指令 | 作用 |
| :--- | :--- |
| `./run_real_demo.sh stack` | 同时启动 Visual Jev-2B 路由服务与统一在线 RL 策略服务 |
| `./run_real_demo.sh tabletop-mixed-adapt cold_online` | 静态桌面零先验冷启双任务在线 RL，适合现场向观众展示从弱到强全过程 |
| `./run_real_demo.sh tabletop-mixed-adapt real_adapt` | 静态桌面先验衰减迁移在线 RL，更快收敛至高展开率与高分拣率 |
| `./run_real_demo.sh tabletop-mixed-demo` | 锁定实机收敛权重，以保守下置信界 `LCB` 零探索波动稳定演示 |
| `./run_real_demo.sh tabletop-shadow <img> cloth_long` | 不通电安全影子推演，输出带选点与净空标注的 `debug_snaps/` 检视图片 |
| `./run_real_demo.sh plot` | 生成双任务在线学习曲线图 `live_heads/real_rl_curve.png` |
| `./run_real_demo.sh rollback cloth` | 无损撤销衣物残差头最近一次异常更新，快递传 `parcel` |
| `./run_real_demo.sh adapt-mixed` | 可选：加装移动传送带后的连续混合流在线适应模式 |
