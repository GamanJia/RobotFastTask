# Real-Robot Static-Tabletop Dual-Task Online RL & Demo Kit v1

本目录面向实验室真实硬件条件：**无传送带、双臂 UR3、AG-105-145 并行夹爪、顶部 RealSense D435i 与单张 8 GB 以上显存显卡**。由 `Visual Jev-2B` 自动识别工程师手动放在桌面上的堆叠衣物或快递袋，再由统一的风险感知在线残差强化学习框架在现场边试边学，直观呈现**衣物展开率与快递翻正分拣成功率同步大幅提升**的完整过程。全部代码彻底脱离 Isaac Sim、OpenUSD 与 40 GB ImageWAM-4B，全栈显存低于 6 GB。

## 1. 开箱两步自检

```bash
python3 verify_weights_manifest.py
CUDA_VISIBLE_DEVICES="" python3 verify_real_kit_e2e.py
```

确认全部最小权重完整且 `T1` 至 `T12` 全部零报错通过。

## 2. 静态桌面 Visual Jev + 衣服与快递双任务在线 RL 一键流程

先在桌面上用胶带贴出已验证 `6/6` 零逆解失败的统一放物区 `x ∈ [-0.16, -0.04] m, y ∈ [0.28, 0.44] m`，按 `calibrate_station.py` 完成桌面高度、相机手眼外参、空桌面 CIE-Lab 背景与平铺衣物面积标定。若现场桌面底色与灯光与仿真绿色带差异较大，先用 `collect_and_finetune_jev_real.py` 拍约 200 帧实景图跑 5 分钟 Visual Jev LoRA 刷新。

随后打开两个终端即可进行完整现场演示与在线 RL：

```bash
# 终端 1：一键拉起 Visual Jev-2B 视觉路由 + 统一在线 RL 策略服务，总显存低于 6 GB
JEV_GPU=0 RL_GPU=0 JEV_LORA_DIR=./real_jev_lora/best_lora ./run_real_demo.sh stack

# 终端 2A：现场冷启动在线 RL 演示，直观展示从初期完成不佳到后期展开率与分拣成功率双提升
# 如需从仿真先验衰减后继续适应，可将参数 cold_online 改为 real_adapt
./run_real_demo.sh tabletop-mixed-adapt cold_online

# 交互快捷键：
#   回车           放入堆叠衣物或反面/正面快递袋、撤离双手后自动路由并执行 1 次 + <0.1 ms 在线更新
#   cl/cs/soft/hard 临时强制按长袖/短袖/软包/硬盒执行 1 次
#   cold           现场一键重置双任务残差头为零先验，重新开始观众演示
#   u              无损回滚刚才那条异常更新
#   ucb / lcb      现场切换在线探索与保守锁定部署
#   p              终端打印前后期衣物展开率 % 与快递分拣成功率 %，并生成 live_heads/real_rl_curve.png

# 终端 2B：收敛后锁定保守部署演示
USE_LIVE_HEADS=1 JEV_LORA_DIR=./real_jev_lora/best_lora ./run_real_demo.sh stack
./run_real_demo.sh tabletop-mixed-demo
```

若后续加装移动传送带，直接使用 `./run_real_demo.sh adapt-mixed` 与 `./run_real_demo.sh deploy` 即可无缝切换。
