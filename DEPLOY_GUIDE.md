# RobotFastTask 真机部署与在线强化学习工程师交接手册

本文档面向负责真机搭建、标定、联调与现场演示的机器人工程师，完整覆盖**算力与硬件清单、数据需求与现场采集清单、软件环境安装、公开基座权重下载、物理工位标定、5 分钟现场视觉路由刷新、夹爪硬件回调接入、静态桌面双任务在线强化学习实操与排障速查**。

当前首要落地场景为**无传送带的静态工作桌面**：由工程师在桌面固定放物框内手动放置**堆叠/褶皱衣物**或**正反面快递袋与薄硬盒**，顶部 RealSense D435i 拍照后由 `Visual Jev-2B` 自动识别物体类别与正反面，双臂 UR3 执行统一的风险感知在线残差强化学习，并在现场直观展现**前几次试次效果一般，经多次实机交互后衣物展开率与快递翻正分拣成功率同步显著提升**的完整闭环。

---

## 一、算力要求与硬件配置清单

### 1. 计算节点算力规格

| 使用场景 | GPU 与显存要求 | 实测显存占用 | CPU / 内存 / 磁盘 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| **完整双任务运行时** | 单张 NVIDIA GPU，**>= 8 GB VRAM**，推荐 RTX 3060 12 GB / 3080 / 4070 / 4090 / Jetson AGX Orin | 约 `5.8 GB`：Visual Jev-2B BF16 约 `5.3 GB` + 在线 RL 服务约 `0.5 GB` | 4 核以上 / `>= 16 GB` RAM / `>= 6 GB` 磁盘 | 无需 40 GB ImageWAM-4B，单卡同时运行路由与双任务在线 RL |
| **现场 5 分钟 Visual Jev LoRA 刷新** | 单张 NVIDIA GPU，**>= 12 GB VRAM**，推荐 16 GB 或 24 GB | `batch_size=2` 约 `10.5 GB`，`batch_size=4` 约 `14.5 GB` | 4 核以上 / `>= 16 GB` RAM / `>= 8 GB` 磁盘 | 若工控机仅 8 GB 显存，可在采集 200 帧实景图后拷贝到实验室 16/24 GB 训练机微调 5 分钟，再将 56 MB `best_lora` 拷回工控机 |
| **仅衣物轻量桌面模式** | 单张 GPU `>= 2 GB` 或**纯 CPU** | GPU 约 `0.55 GB`；纯 CPU 单次规划约 `0.3 s` | 4 核以上 / `>= 8 GB` RAM / `>= 1 GB` 磁盘 | 不加载 `Visual Jev-2B`，仅运行堆叠衣物 RGB-D 在线 RL |

### 2. 物理硬件与接线规范

- **工控机系统**：Ubuntu 22.04 LTS 或 Ubuntu 20.04 LTS，内核支持 `ur_rtde` 实时网卡通信与 `librealsense2` USB 3.0 采集。
- **双臂 UR3 机器人**：
  - 左臂与右臂通过千兆交换机接入同一局域网，开启远程控制模式，确认 30004 端口 RTDE 通信畅通；
  - 默认地址为左臂 `192.168.1.101`、右臂 `192.168.1.102`，可通过环境变量 `LEFT_IP` 与 `RIGHT_IP` 覆盖。
- **双臂 AG-105-145 并行夹爪**：需要提供两个 Python 回调，分别读取左右爪实时张开宽度与下发左右爪目标张开宽度，单位均为**米**，有效行程 `[0.0, 0.145] m`。
- **顶部 RealSense D435i 相机**：垂直俯拍或微倾俯拍工作桌面，USB 3.0 直连工控机，确认 `640×480 @ 30 Hz` 彩色流与深度流同步稳定，且已安装最新相机固件。
- **静态桌面与胶带放物区**：
  - 工作台无需传送带，桌面颜色不限木色、白色或黑色防滑垫，建议铺设哑光防滑桌垫以防止快递袋翻转时过度打滑；
  - **关键硬指标**：请在桌面中心贴出一个 **`12 cm × 16 cm` 彩色美纹纸放物框**，对应世界坐标系 **`x ∈ [-0.16, -0.04] m, y ∈ [0.28, 0.44] m`**。实测验证只要衣物堆与快递袋中心放入该框内，衣物双臂甩铺与软包/硬盒全部 6 组翻转臂均保持 `100%` 零逆解失败与 `>= 14.0 mm` 桌面净空。

### 3. 数据需求与现场采集清单

**本项目无需从开发端拷贝任何仿真训练集或专家示教录像。** 全部离线训练权重约 `65 MB` 已内置在本仓库中；真机侧只需在实体工位上用自己的顶部 D435i 相机按自带脚本采集极少量现场标定与适配图，全程约 **10 至 15 分钟**，无需任何第三方画框标注工具：

| 数据项 | 归属与获取方式 | 数量与耗时 | 必需程度与用途 |
| :--- | :--- | :--- | :--- |
| 仿真训练数据集与专家录像 | **无需拷贝** | `0 B` | 离线权重已训练完成并内置于仓库，真机侧完全不需要仿真原始数据 |
| 公开基座模型 `dinov2-small` 与 `Jev-Vision-2B` | 运行 `scripts/download_pretrained_bases.py --hf-mirror` 下载；仅工控机完全断网时由开发端 U 盘拷入 `models/pretrained_base/` | 约 `4.3 GB` | 必需，作为冻结外观特征与 2B 视觉路由底座 |
| 空桌面背景图、桌面角点坐标与平铺衣物基准照 | 现场使用 `calibrate_station.py` 一键采集 | 30 帧空桌图 + 4 至 6 个角点坐标 + 长短袖平铺照各 1 张，约 5 分钟 | **必需**，用于摆脱绿带背景限制、求解手眼外参并标定现场衣物 100% 展开面积分母 |
| Visual Jev-2B 现场实拍微调图 | 现场使用 `collect_and_finetune_jev_real.py` 按类自动连拍并切分清单 | 仅做长袖与软包需 5 类共 **150 帧**，覆盖长短袖与软/硬盒全部类别需 9 类共 **270 帧**；采图约 3 分钟、微调约 5 分钟 | **强烈建议**，消除仿真绿带与真实木桌/白桌/黑垫及室内灯光的外观域差，保证物体路由与二维码朝上判断准确率 |
| 真机在线 RL 实机交互样本 | **无需提前采集**，演示时由 `static_tabletop_rl.py` 自动记录到 `live_heads/` | 现场交替放料，堆叠衣物约 **25–40 次**、单类快递袋约 **12–20 次** | 现场边试边学，实时更新轻量在线残差头并绘制收敛曲线 |

> 现场实物道具自备即可：准备 1 至 2 件常见长短袖衣物，以及 1 至 2 个带真实二维码面单的软包快递袋或薄硬纸盒，无需与仿真资产颜色或尺寸完全一致。

---

## 二、软件环境部署与权重开箱校验

### 1. 安装统一 Python 3.11 环境

`IntelligenceLab/Jev-Vision-2B` 基于 `Qwen3_5` 线性注意力架构，必须使用 **`transformers==5.20.1`、`peft==0.22.0` 与 `fla-core>=0.6.0`**。已实测验证 `DINOv2-Small`、`Visual Jev-2B` 与全部真机在线 RL 模块均可在**同一个 Python 3.11 虚拟环境**下无冲突运行：

```bash
git clone https://github.com/GamanJia/RobotFastTask.git
cd RobotFastTask

python3.11 -m venv .venvs/fasttask
source .venvs/fasttask/bin/activate
pip install --upgrade pip

# 1) 根据本机 nvidia-smi 显示的 CUDA 版本安装 PyTorch，以下为 CUDA 12.6 示例
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126

# 2) 安装 Visual Jev-2B、在线 RL、视觉感知与真机驱动全部依赖
pip install -r requirements.txt
```

> 若只部署**仅衣物轻量模式**而不启动 `Visual Jev-2B`，可改用 `pip install -r requirements_cloth_only.txt`，无需安装 `fla-core` 与 `transformers 5.20.1`。

### 2. 下载两份公开基座模型

仓库已直接内置全部 **65 MB 定制训练权重与运动学防撞缓存**，只需用配套脚本拉取两份公开 HuggingFace 基座模型 `facebook/dinov2-small` 约 `85 MB` 与 `IntelligenceLab/Jev-Vision-2B` 约 `4.2 GB`：

```bash
# 国内网络强烈推荐加 --hf-mirror 使用高速镜像
python3 scripts/download_pretrained_bases.py --hf-mirror

# 若仅需轻量衣物模式，只下载 85 MB DINOv2-Small
python3 scripts/download_pretrained_bases.py --cloth-only --hf-mirror
```

如果实验室真机工控机处于完全离线内网，也可先在有网机器执行上述脚本，再将 `models/pretrained_base/` 目录整体通过 U 盘或 `rsync` 拷贝到工控机相同路径下。

### 3. 全量权重清单与 13 项开箱自检

| 资产与权重 | 相对路径 | 体积 | 来源 | SHA-256 前 12 位 |
| :--- | :--- | :--- | :--- | :--- |
| UR3+AG 数值运动学缓存 | `deploy/real_robot_online_rl_v1/assets/ur3_ag_kinematics_cache.npz` | 10 KB | 仓库内置 | `802e8b0f9f79` |
| 90 Hz 3D-FK 防撞网格缓存 | `deploy/real_robot_online_rl_v1/assets/ur3_fk_clearance_cache.npz` | 154 KB | 仓库内置 | `bb8d7379af06` |
| 冻结衣物主干网络 | `models/rl/cloth_v9/learning_curve/v9_dense_pair_warmstart.pt` | 10 MB | 仓库内置 | `285e1a50856e` |
| 衣物在线残差头先验 | `runs/unified_bayes_exp/bayes_heads/ub_inv_core10_ls30.pt` | 4 KB | 仓库内置 | `346b0de488cc` |
| 快递在线残差头先验 | `models/rl/parcel_v3/parcel_v3_champion.pt` | 7.3 KB | 仓库内置 | `40cab271b8cf` |
| Visual Jev-2B v2.2 LoRA | `models/offline/visual_jev_2b_v22/best_lora/adapter_model.safetensors` | 56 MB | 仓库内置 | `844e32642362` |
| Visual Jev 温度标定文件 | `models/offline/visual_jev_2b_v22/best_lora/jev_calibration.json` | 4.8 KB | 仓库内置 | `bd9a3621d398` |
| 冻结外观编码器基座 | `models/pretrained_base/dinov2-small/` | 85 MB | 脚本下载 | `ae1e99fcefd5` |
| 视觉路由 2B 基座 | `models/pretrained_base/Jev-Vision-2B/` | 4.2 GB | 脚本下载 | 目录完整性校验 |

执行开箱校验，确认零文件缺失且 `T1` 至 `T13` 全部零报错通过：

```bash
cd deploy/real_robot_online_rl_v1
python3 verify_weights_manifest.py
CUDA_VISIBLE_DEVICES="" python3 verify_real_kit_e2e.py
```

13 项自动测试依次覆盖：
- `T1–T2`：零仿真模块导入、脱离 OpenUSD 正逆解与动态桌面抬高净空验真；
- `T3–T4`：黑桌绿衣 CIE-Lab 背景减除抗阴影、带径向畸变 `solvePnP` 手眼外参标定；
- `T5–T6`：真机 `1g` 长短袖甩铺与软/硬快递纯物理翻转零逆解失败、单步方差加权更新与原子落盘；
- `T7–T9`：影子混合流闭环、先验衰减无偏性与一键回滚、边界截断拦截与 30 Hz 防抖触发；
- `T10–T12`：现场 Visual Jev 4 路训练清单生成、静态桌面 RGB-D 堆叠衣物人手安全门控与抓高计算、静态桌面 `Visual Jev` 双任务 `cold_online` 全链路收敛与双子图绘制；
- `T13`：静态桌面最左缘包裹无误裁校验、OpenCV 畸变外参深度高度反投影、多终端并发 AF_UNIX 回滚不阻塞、冷启日志自动归档与未接夹爪安全拦截校验。

---

## 三、物理工位标定与硬件接入

首次在实体工作台上运行前，请严格按顺序完成以下 4 个准备步骤。

### 第 1 步：实测写入工位参数并做零位净空自检

复制默认模板生成本机配置文件：

```bash
cd deploy/real_robot_online_rl_v1
cp default_workstation_calib.json workstation_calib.json
```

用实测物理尺寸编辑 `workstation_calib.json` 中的关键字段：

| 配置字段 | 含义与实测方法 |
| :--- | :--- |
| `belt.speed_m_s` | 静态桌面务必保持 **`0.0`** |
| `belt.top_z_m` | 实测桌面相对世界坐标原点的精确高度，单位米，精度需到毫米级 |
| `belt.center_y_m` / `belt.width_y_m` | 工作放物区的中心 Y 坐标与 Y 方向总宽度，单位米 |
| `belt.seg_mode` | 静态桌面务必保持 **`"bg_model"`**，彻底摆脱绿带限制 |
| `robot.base_left_xyz` / `robot.base_left_rpy_deg` | 左臂 UR3 基座中心在统一世界坐标系下的位置与 `[roll, pitch, yaw]` 姿态角，单位米与度 |
| `robot.base_right_xyz` / `robot.base_right_rpy_deg` | 右臂 UR3 基座中心在统一世界坐标系下的位置与 `[roll, pitch, yaw]` 姿态角，单位米与度 |
| `camera.fx, fy, cx, cy, dist_coeffs` | 通过 `pyrealsense2` 读出的 D435i `640×480` 彩色流真实出厂内参与 5 项畸变系数 |
| `safety.dry_run` | **双钥匙硬件互锁开关**：标定与带实景相机空跑期间保持 **`true`**，此时实时相机、Visual Jev 与在线 RL 均可全链路联调但机械臂电机完全锁定；确认无误准备通电动作前再改为 `false` |
| `safety.max_joint_vel_rad_s` | 首次上实机先设为保守值 **`1.80`**，确认轨迹与防撞无误后再调至 `2.30` |
| `safety.fk_guard_mm` | 全身连杆与桌面最小净空红线，默认 **`14.0 mm`**，任何规划或下发步越界立刻拦截 |
| `physics.cloth_grasp_min_width_m` / `cloth_grasp_max_width_m` | 真机夹紧单件布料时夹爪编码器读数上下限，默认 `[0.0004, 0.0100] m`，按真实夹爪校准 |

随后运行零位净空自检，确认双臂回零后全身任意点距离真实桌面均大于 `14.0 mm`：

```bash
python3 calibrate_station.py --calib workstation_calib.json --verify-fk
```

### 第 2 步：手眼外参、空桌面背景与平铺面积标定

1. **手眼外参标定**：在工作桌面上放置至少 4 个不共线、推荐 6 个带微小高度差的标定角点，用卷尺或末端轻触测量它们在世界坐标系下的 `[x, y, z]`，配合相机画面里对应的像素坐标 `[u, v]` 写入 `markers.json`，格式为 `{"world_xyz_m": [[x1,y1,z1], ...], "pixel_uv": [[u1,v1], ...]}`，随后求解外参并检查最大重投影误差必须 **`< 1.5 px`**：

```bash
python3 calibrate_station.py --calib workstation_calib.json --solve-extrinsics markers.json
```

2. **空桌面 CIE-Lab 背景建模**：清空桌面并确保双手离开视野，连续采集 30 帧空桌面图像生成 `belt_bg_model.npz`，自动写入 `workstation_calib.json`：

```bash
python3 calibrate_station.py --calib workstation_calib.json --capture-bg --n-frames 30
```

3. **平铺标准衣物面积标定**：分别把现场使用的长袖与短袖衣物完全手工铺平在桌面上各拍一张照片 `flat_long.jpg` 与 `flat_short.jpg`，标定 100% 展开面积分母，使在线 RL 的展开率百分比严格反映现场衣物尺寸：

```bash
python3 calibrate_station.py --calib workstation_calib.json --calibrate-flat-cloth long --image flat_long.jpg
python3 calibrate_station.py --calib workstation_calib.json --calibrate-flat-cloth short --image flat_short.jpg
```

### 第 3 步：5 分钟现场实拍图刷新 `Visual Jev-2B` 路由

仓库内置的 `visual_jev_2b_v22` LoRA 是在仿真绿色传送带上训练的；部署到真实实验室的木桌、白桌或黑垫与室内灯光后，**强烈建议花 5 分钟用现场 D435i 采约 200 帧实景图重新微调一次 LoRA**，让空桌、堆叠衣物、反面/正面软包与反面/正面硬盒的识别及翻后二维码朝上验收准确率稳定接近 `100%`。

依次在桌面摆放对应物体，每类采集 30 帧，拍摄期间可轻微旋转或改变褶皱形态以增加多样性：

```bash
python3 collect_and_finetune_jev_real.py --data-dir real_jev_data --collect-label EMPTY --n-frames 30
python3 collect_and_finetune_jev_real.py --data-dir real_jev_data --collect-label CLOTH_LONG_WRINKLED --n-frames 30
python3 collect_and_finetune_jev_real.py --data-dir real_jev_data --collect-label CLOTH_LONG_FLAT --n-frames 30
python3 collect_and_finetune_jev_real.py --data-dir real_jev_data --collect-label CLOTH_SHORT_WRINKLED --n-frames 30
python3 collect_and_finetune_jev_real.py --data-dir real_jev_data --collect-label CLOTH_SHORT_FLAT --n-frames 30
python3 collect_and_finetune_jev_real.py --data-dir real_jev_data --collect-label SOFT_DOWN --n-frames 30
python3 collect_and_finetune_jev_real.py --data-dir real_jev_data --collect-label SOFT_UP --n-frames 30
python3 collect_and_finetune_jev_real.py --data-dir real_jev_data --collect-label HARD_DOWN --n-frames 30
python3 collect_and_finetune_jev_real.py --data-dir real_jev_data --collect-label HARD_UP --n-frames 30

# 自动切分 train/val 清单并启动 200 步 LoRA 微调与温度标定，单卡 16/24 GB 约 5 分钟完成
python3 collect_and_finetune_jev_real.py --data-dir real_jev_data --build-manifests --train --gpu 0
```

> 若现场只演示长袖衣物与软包快递袋，仅采集用到的类别亦可正常运行。微调产物自动保存至 `real_jev_lora/best_lora`，其中已包含新的 `jev_calibration.json`。

### 第 4 步：接入单文件夹爪驱动并跑零动作影子核验

1. **接入夹爪驱动**：只需修改唯一的单文件 `deploy/real_robot_online_rl_v1/gripper_driver.py`，在 `AG105GripperDriver` 中填入实验室实际的 AG-105-145 通信代码，并将文件顶部的 `GRIPPER_DRIVER_IMPLEMENTED` 改为 `True`：
   - `connect()`：建立左右夹爪 Modbus/RS485/URScript/ROS2 连接；
   - `read_widths_m() -> tuple[float, float]`：返回实时 `(左爪张开宽度_米, 右爪张开宽度_米)`，范围 `[0.0, 0.145] m`；
   - `write_widths_m(width_left_m: float, width_right_m: float) -> None`：下发左右夹爪目标张开宽度，单位米；
   - `close()`：程序退出或 `Ctrl+C` 时安全释放串口/句柄。
   **未接线安全拦截**：只要 `GRIPPER_DRIVER_IMPLEMENTED` 仍为 `False`，将 `safety.dry_run` 改为 `false` 启动时系统会主动报错拒绝机械臂上电动作，彻底杜绝空爪甩臂事故。机械臂本体已内置 `rtde_control.servoJ` 30 Hz 节拍下发、实体急停轮询与退出自动 `servoStop()`。

2. **零通电影子核验与带实景相机空跑**：先用现场顶部相机对桌面堆叠衣物和快递袋各拍一张照片 `site_cloth.jpg` 与 `site_parcel.jpg` 跑影子推演，检查 `debug_snaps/tabletop_*_pre.jpg` 中的绿框、选点、`depth=ON` 抓高与净空：

```bash
./run_real_demo.sh tabletop-shadow site_cloth.jpg cloth_long
./run_real_demo.sh tabletop-shadow site_parcel.jpg soft_down
```

影子图确认无误后，先保持 `workstation_calib.json` 中 **`safety.dry_run = true`**，启动双服务与 `./run_real_demo.sh tabletop-mixed-adapt cold_online`，即可在不触发任何机械臂运动的前提下，用真实 D435i 实拍桌面衣物与快递袋完整联调 `Visual Jev-2B` 识别、深度抓高与放物区引导，全部通过后再将 `safety.dry_run` 改为 `false` 正式通电。

---

## 四、静态桌面双任务在线 RL 实操与现场演示指南

确认影子核验画框与净空完全正常后，将 `workstation_calib.json` 中 `safety.dry_run` 改为 `false`，手握实体急停拍钮开始实机在线 RL。

### 1. 两种真机在线 RL 起点对比

| 起点参数 | 内部机制 | 推荐用途 | 预期收敛所需实机次数 |
| :--- | :--- | :--- | :--- |
| **`cold_online`** | 将衣物与快递两个在线残差头重置为零先验、计数归零，关闭过强的离线自信 | **面向观众与老师的现场演示**：最直观呈现前几次完成不佳，经反复尝试后展开率与分拣成功率从低到高肉眼飙升 | 堆叠衣物 **25–40 次**，约 15–25 分钟；单类快递袋 **12–20 次**，约 8–12 分钟 |
| **`real_adapt`** | 保留仿真先验均值，同时按 `gamma=0.15` 与 `0.25` 温和放大不确定度，使实机数据迅速主导更新 | **追求最快落地收敛**：跳过最粗糙的冷启摸索，快速适应真实 `1g` 重力、桌垫摩擦与布料手感 | 堆叠衣物 **15–25 次**，约 10–15 分钟；单类快递袋 **8–12 次**，约 5–8 分钟 |

### 2. 启动双服务与现场交互执行

打开两个终端：

```bash
# 终端 1：拉起 Visual Jev-2B 视觉路由服务 + 统一在线 RL 策略服务
cd deploy/real_robot_online_rl_v1
JEV_GPU=0 RL_GPU=0 JEV_LORA_DIR=./real_jev_lora/best_lora ./run_real_demo.sh stack

# 终端 2：启动静态桌面 Visual Jev 双任务在线 RL 交互主程序
# 演示从零到强请用 cold_online；快速迁移请用 real_adapt
LEFT_IP=192.168.1.101 RIGHT_IP=192.168.1.102 ./run_real_demo.sh tabletop-mixed-adapt cold_online
```

> 若未做第 3 步现场微调，想先测试自带的 `visual_jev_2b_v22` LoRA，直接省略 `JEV_LORA_DIR=...` 环境变量即可。

### 3. 工程师现场放料与演示节奏

1. **放料与撤手**：工程师随机揉皱/堆叠一件衣物，或随机正面/反面摆放一个软包或硬盒快递袋到**桌面美纹纸框内**，双手彻底离开相机视野。
2. **一键触发**：在终端 2 直接按 **`回车`**。
   - **人手安全门控**：系统先连拍 3 帧检测画面像素运动，只要人手未撤干净或布料仍在晃动，立刻拦截并提示 `motion_detected_hands_not_clear`，机械臂绝不误动。
   - **越界放料提醒**：若快递袋放偏出了胶带框，终端会直接给出厘米级提示如 `Nudge soft parcel ~4.5 cm left (-X)`，轻推入框后再按回车即可。
   - **自动路由与执行**：`Visual Jev-2B` 自动判别当前物体。正面快递直接零接触放行；堆叠衣物读取对齐深度自适应抓高并执行真机 `1g` 甩铺；反面快递袋在 6 组安全翻转臂中做探索并执行纯物理翻正。
   - **自动打分与实时学习**：机械臂平滑回零撤出视野后，衣物通过俯视展开面积与夹爪编码器自动打分，快递通过 `Visual Jev-2B` 的 `Q3` 二维码朝上验收结合居中度自动打分。对应任务的轻量残差头在 **`< 0.1 ms`** 内完成方差加权一步更新并原子保存到 `live_heads/`，同时记录进 `live_heads/real_rl_history.jsonl`。
3. **典型视觉变化预期**：
   - **第 1–8 次试次**：系统处于高不确定度探索阶段，衣物会试探边缘或偏厚区域，展开率常停留在 `40%–55%`；反面快递袋会逐一试探 6 组不同翻转臂，部分参数臂力矩或落点不足导致翻不过去。
   - **第 10–20 次试次**：系统迅速记住哪些抓点组合在真实 `1g` 下不夹空且铺得开、哪几组翻转臂适配当前桌垫摩擦与包裹重量，衣物展开率爬升至 `65%` 以上，快递单次翻正成功率快速跳升。
   - **第 25–40 次试次**：探索不确定度明显收敛，双任务进入稳定高水平阶段，随时可输入 `p` 导出前后期对比曲线投屏。

### 4. 终端交互快捷键速查

| 输入按键 | 功能说明 |
| :--- | :--- |
| **`回车`** | 由 `Visual Jev-2B` 全自动识别桌面物体并执行 1 次操控与在线 RL 更新 |
| `cl` / `cs` | 绕过路由，临时强制按**长袖衣物**或**短袖衣物**执行 1 次 |
| `soft` / `hard` | 绕过路由，临时强制按**反面软包**或**反面硬盒**执行 1 次 |
| **`p`** | 立即在终端打印**前期 vs 后期衣物展开率 `%` 与快递分拣成功率 `%`**，并生成双子图 `live_heads/real_rl_curve.png` |
| **`u`** | 无损撤销刚才那一次异常更新，避免某次误挂或人手碰歪污染学习曲线 |
| **`cold`** | 现场一键清零双任务残差头，随时为下一批观众重开一轮完整的从弱到强在线学习演示 |
| `ucb` / `lcb` | 现场动态切换乐观探索 `explore_ucb` 与保守锁定 `deploy_lcb`，直观对比探索与锁定效果 |
| `q` | 安全退出交互程序 |

### 5. 锁定收敛权重进入长期稳定演示

在线 RL 跑完收敛后，重启双服务并打开 `USE_LIVE_HEADS=1` 自动加载 `live_heads/cloth_real_online.pt` 与 `live_heads/parcel_real_online.pt`，切换为保守下置信界 `deploy_lcb` 进入零探索波动的高稳定性演示：

```bash
# 终端 1：加载实机在线 RL 收敛权重
USE_LIVE_HEADS=1 JEV_LORA_DIR=./real_jev_lora/best_lora ./run_real_demo.sh stack

# 终端 2：锁定保守 deploy_lcb 混合桌面演示
LEFT_IP=192.168.1.101 RIGHT_IP=192.168.1.102 ./run_real_demo.sh tabletop-mixed-demo
```

---

## 五、可选扩展：移动传送带连续混合流模式

若后续工位加装了真实传送带，本部署包无需改写算法即可无缝切换：

1. 将 `workstation_calib.json` 中的 `belt.speed_m_s` 改为真实实测带速如 `0.12`，其余手眼标定与空皮带背景建模流程完全一致。
2. 终端 1 照常启动 `./run_real_demo.sh stack`。
3. 终端 2 先用录制的真实空/带料视频运行零动作影子回放确认入口触发与带速前馈无误：

```bash
./run_real_demo.sh shadow real_belt_recording.mp4
```

4. 确认 `debug_snaps/` 选点与净空无误后，开启实机移动带在线适应或保守部署：

```bash
./run_real_demo.sh adapt-mixed
# 收敛锁定后
./run_real_demo.sh deploy
```

---

## 六、安全红线与现场排障速查表

### 现场必须遵守的四条安全红线

1. **首次通电必须限速且手握急停**：前 5 次实机测试务必保持 `safety.max_joint_vel_rad_s <= 1.80`，测试区域内严禁站人或将手伸入机械臂包络面。
2. **严禁关闭 90 Hz FK 桌面净空护栏**：不要将 `safety.fk_guard_mm` 调低于 `12.0 mm`，桌面加铺防滑垫后必须同步重新测量更新 `belt.top_z_m`。
3. **修改物理布局必须重标外参**：只要移动过相机支架、桌子位置或双臂底座，必须重跑 `--verify-fk`、`--solve-extrinsics` 与 `--capture-bg`。
4. **异常试次立刻回滚**：遇到布料钩住夹爪、人手误碰或触发保护停机时，先恢复安全，再输入 `u` 撤销该次更新，避免脏样本拖偏在线残差头。

### 常见现场问题排障表

| 现场报错或异常现象 | 根本原因 | 解决方案 |
| :--- | :--- | :--- |
| `transformers` 报错找不到 `Qwen3_5ForConditionalGeneration` | `transformers` 版本低于 `5.20.1` | 激活 `.venvs/fasttask` 并严格安装 `requirements.txt` 中的 `transformers==5.20.1`、`peft==0.22.0`、`fla-core>=0.6.0` |
| `Visual Jev` 把快递袋误认成衣物，或二维码正反判别不稳 | 真实桌面颜色、反光或灯光与仿真绿带存在明显域差 | 执行第三章第 3 步，用现场相机拍约 200 帧实景图跑 5 分钟 `collect_and_finetune_jev_real.py --train`，启动时传入 `JEV_LORA_DIR=./real_jev_lora/best_lora` |
| 终端提示 `Nudge soft/hard parcel ~X cm left/right` | 快递袋摆放中心落在了 `[-0.16, -0.04] m` 放物框外 | 按提示方向轻推快递袋回到美纹纸框内，再按回车 |
| 终端提示 `motion_detected_hands_not_clear` | 人手刚撤离或物体仍在微动，触发安全门控 | 彻底撤离双手并等待半秒静止后再按回车 |
| 衣物实际夹住但终端始终判定夹空 `reward=0.10` | 真实布料压缩厚度超出了默认夹爪有效宽度窗 `[0.0004, 0.0100] m` | 手动夹持现场衣物读取编码器真实宽度，更新 `workstation_calib.json` 中 `cloth_grasp_min_width_m` 与 `cloth_grasp_max_width_m` |
| 堆叠衣物抓点偏低蹭到桌面或偏高抓空 | D435i 未开启彩色对齐深度或桌面高度 `belt.top_z_m` 测偏 | 检查 `debug_snaps/tabletop_*_pre.jpg` 顶部是否显示 `depth=ON`，并重新核实 `top_z_m` 与手眼外参重投影误差 |
| 某次实机意外怕影响展示曲线 | 异常试次已经写入残差头与历史日志 | 终端直接输入 `u` 回车无损回滚该次更新；若需重头开始向下一批观众演示，输入 `cold` 即可一键重置 |
