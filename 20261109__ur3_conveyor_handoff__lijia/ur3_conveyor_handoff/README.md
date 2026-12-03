# UR3 传送带衣物交接与展平

项目当前保留新 52 条专家数据训练的 π0.5 全参数 2000 步模型，与此前交付包中的模型一致。训练和模型评测保持暂停。

## 目录

```text
data/
  train/                          当前模型训练集：52 条、8944 帧
  validation/                     历史验证集：6 条、1004 帧
  normalization/pi05_fullparameter/  训练集归一化统计
  recordings/                     专家采集原片入口
  lerobot/                        历史导出数据及兼容路径
  fast_manipulation/               场景、衣物等公共资产
models/
  pi05/fullparameter/2000/         最佳模型，含参数、归一化和优化器状态
  best/                           指向上面的模型
train/fullparameter/              全参数训练代码与参数说明
experiments/
  fullparameter/best_2000/         该模型的训练日志、指标和训练记录
  history/                        已删除实验的关键结果记录
eval/                            模型评测说明及视频入口
  protocols/                     固定案例协议与离线评测流程
  quality/                       数据与评测质量检查，不启动模型或仿真
releases/
  best_model_2000/                 可交付的单模型包与压缩包
  huggingface_clothingdata/        HF 数据发布目录和上传记录
code/                             保留的公共场景、专家采集及通用工具
runs/                             原始专家采集回合及历史路径兼容入口
docs/                             项目说明、清理与迁移清单
```

以上目录均相对本项目根目录。代码和文件使用英文小写、下划线命名；模型、数据、训练代码、实验记录分别存放。`fullparameter` 表示全参数训练。

## 常用入口

| 内容 | 位置 |
| --- | --- |
| 最佳模型 | [models/best](models/best) |
| 训练入口 | [train/fullparameter/train_pi05.py](train/fullparameter/train_pi05.py) |
| 训练参数 | [train/fullparameter/config.json](train/fullparameter/config.json) |
| 训练指标 | [experiments/fullparameter/best_2000/training](experiments/fullparameter/best_2000/training) |
| 全部 6 例模型测试录像 | [eval/best_model_2000/index.html](eval/best_model_2000/index.html) |
| 专家原片索引 | [data/recordings/index.json](data/recordings/index.json) |
| 单模型交付包 | [releases/best_model_2000/package/README.txt](releases/best_model_2000/package/README.txt) |
| 压缩包 | [releases/best_model_2000/best_model_2000.tar.zst](releases/best_model_2000/best_model_2000.tar.zst) |
| 目录迁移说明 | [docs/project_layout_20261116/README.md](docs/project_layout_20261116/README.md) |
| 新数据验收与评测流程 | [docs/data_acceptance_and_evaluation.md](docs/data_acceptance_and_evaluation.md) |

## 数据与结果

专家数据来自仿真中的程序化专家。每条轨迹有主相机、左腕、右腕三路 RGB，以及 14 维双臂关节与夹爪状态。训练输入视频共 174 个；专家采集原片另有 227 个，对应同一批 58 条轨迹。

`data/validation` 是训练期间使用过的历史验证集。历史文档有时称它为测试集，整理时保留其验证集名称。模型闭环测试的 6 个案例录像在 `eval/best_model_2000`。

交付评测中，右手抓持为 4/6，双手同时抓持为 4/6，平均最终衣身展开率 49.205%。抓持取自仿真 attachment 事件，尚不能据此认为稳定交接、充分展开或夹爪抖动已经解决。结果与全部失败案例一并保留。

## 公共采集工程

`code/fast_manipulation`、`code/UR3_Conveyor_Scene`、`code/scripts`、公共工具和原始数据采集目录保留原位。`/data1/zw/robotics/llj/qjl`、`qjl_data` 及其他用户的采集进程保持原状。

原交接包的场景、专家动作和造数据说明见 [docs/scene_and_expert_collection.md](docs/scene_and_expert_collection.md)。任务背景与环境说明仍在 [任务方案.md](任务方案.md)、[环境安装与注意事项.md](环境安装与注意事项.md)。

原 `runs/fast_manipulation/pi05_d65_new52_20261112`、原数据路径及训练模块路径通过相对符号链接兼容。移动的训练源码字节保持不变。后续使用上面的规范路径。

## 训练侧准备（2026-11-16）

[执行链路离线复核](experiments/diagnostics/execution_chain_20261116/index.html) 保存现有 6 例测试的指令对齐、夹爪滤波、关节步长限制、间隙保护和实测跟踪曲线。

[多次噪声采样训练入口](train/fullparameter/train_multidraw.py) 及 [说明](train/fullparameter/README.md) 提供每条观测 1/4/8 次采样的独立实现。CPU 检查结果在 `experiments/diagnostics/training_preparation_20261116/`。训练和仿真继续暂停。

## 新数据验收与离线评测（2026-11-16）

[验收工具](data/tools/README.md) 支持原始回合名单及导出训练/验证数据，只读检查数值、时钟、来源重叠、三路视频及末态质量，生成带人工复核的页面。[模型评测流程](eval/protocols/README.md) 使用固定名单给保存的结果计分，缺失案例留在分母，实际夹牢等未确认项保留未知。

已用旧 58 条数据与最佳模型 6 例保存结果回归；报告入口见 [准备记录](docs/data_acceptance_and_evaluation.md)。这些是离线文件检查，未启动新训练、推理或仿真，也未修改公共采集工程。
