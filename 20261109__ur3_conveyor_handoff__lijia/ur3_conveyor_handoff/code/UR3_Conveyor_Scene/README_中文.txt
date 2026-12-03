UR3 双臂 + 窄传送带：可搬运场景包

本包对应 2026-10-27 当前仿真：两台 UR3（非 UR3e），DH Robotics
AG-105-145-W-S 夹爪，D435i 主相机、两台 D405 腕部相机、灰色长袖衣服。
桌面 4.2 × 3.15 m，台面距地面 0.92 m；传送带 3 × 0.38 m，
带面距桌面 0.10 m，向右运行速度 0.20 m/s。衣服沿带宽方向初始每侧留约
2.75 cm。主相机支架紧靠传送带后侧框架，间隙约 1 cm。

1. 解压和复制

把 ZIP 文件复制到本地或 U 盘，在目标电脑解压。请保留整个
UR3_Conveyor_Scene 目录，不能只复制 USD 文件或单个脚本。
场景模型和贴图均包含在包内，不需要访问原电脑的 /home/cizhang 目录。

进入解压目录后，可以执行：
  python3 verify_package.py
显示 OK 表示清单内文件完整。

2. 在 Isaac Sim 里查看场景

使用 Isaac Sim 的 File > Open 打开：
  scene/current_scene.usdc

该文件已经包含组合好的几何、布局、关节和物理属性；所需的 6 张衣服贴图
位于 scene/textures/，通过相对路径引用。OmniPBR 材质使用 Isaac 自带模块。

这是查看布局的入口。直接打开 USD 后按 Play 不等于原来的完整演示：
传送带驱动、机械臂保持和衣服落桌后复位由 Python 控制，需要下面的运行入口。

3. 在目标 Linux 电脑上运行

当前验证版本：Isaac Sim 6.1.0.0、Python 3.12。
本包附带当前使用的 Isaac Lab 源码子集；不要求把源码装到原电脑的固定路径。
不含 Isaac Sim 安装程序、显卡驱动或完整虚拟环境。目标 Python 环境还需具备
运行依赖；先运行预检查看缺失项。不能保证 Isaac Sim 5.x 的衣服物理行为一致。

进入 runtime 目录，以目标电脑自己的 Python 入口执行，例如：
  cd runtime
  ISAAC_PYTHON=/path/to/isaac-sim/python.sh bash run.sh --check
  ISAAC_PYTHON=/path/to/isaac-sim/python.sh bash run.sh

如果 Isaac Sim 装在 Python 虚拟环境里，将上面的入口换成：
  ISAAC_PYTHON=/path/to/venv/bin/python bash run.sh --check
  ISAAC_PYTHON=/path/to/venv/bin/python bash run.sh

默认打开本地界面，不依赖原电脑的网页地址、IP、WebRTC 服务或 systemd 服务。
实际执行效果：UR3 保持初始姿态；衣服从左向右输送，落到桌面后自动回到左端。
此包不运行叠衣服策略，也不连接真实机械臂。

可选：运行有限时长的无界面验证：
  ISAAC_PYTHON=/path/to/venv/bin/python bash run.sh --validate --transport-seconds 20

4. 文件说明

  scene/                 可直接打开的场景、贴图和预览图片
  runtime/               运行脚本、重建所需资产、初始状态和兼容的框架源码
  SCENE_PARAMETERS.json  当前场景尺寸、相机位置、速度和环境版本
  MANIFEST.json          文件大小和 SHA-256 清单
  verify_package.py      不依赖仿真器的文件完整性检查
  VALIDATION.json        本次打包和移动目录验证结果

运行脚本沿用当前场景的物理设置，包括衣服场景重力及机械臂重力补偿。
参数详见 SCENE_PARAMETERS.json。物理结果仍可能受 GPU、驱动和依赖版本影响。
第三方源码的版权和许可证保留在各自目录中。
