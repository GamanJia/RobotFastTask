"""M3: 用 LeHome 示教从 pi05_base 微调我们自己的 π0.5 (openpi 原生 JAX 流程, 不改 openpi 源码)。

这里定义 LeHome 的数据变换和 TrainConfig, 运行时注册进 openpi 的配置表, 再调官方的 compute_norm_stats / train 入口。
数据: LeHome 合并示教转成的 LeRobot v2.1 (setup_t3_m3.sh), HF_LEROBOT_HOME 指到 $T3_DATA/lerobot/work,
      repo_id = lehome/four_types_merged (1000 回合, 4 类衣服, 30 fps 标称, 3 路 480x640 相机, 12 维关节)。
相机: 顶视 -> base_0_rgb, 左腕 -> left_wrist_0_rgb, 右腕 -> right_wrist_0_rgb。
动作: 12 维 = 每臂 5 个关节 + 1 个夹爪; 关节用相对动作 (相对当前状态), 夹爪用绝对值 (同 openpi 的 ALOHA 做法)。
配置:
  pi05_lehome_lora  单卡 LoRA (gemma_2b_lora + gemma_300m_lora), batch 32, 30k 步, 不用 EMA (同 openpi 的 low_mem 配方)
  pi05_lehome_full  全量微调, 2 卡 FSDP, batch 32, 30k 步, EMA 0.999 (同 pi05_libero 的配方, batch 从 256 降到 32)
  pi05_lehome_debug 演练用: 迷你 Gemma ("dummy") + 冻结的 SigLIP, 不加载权重, batch 4, CPU 上也能跑 (测多进程流程)
  pi05_lehome_full_rtc  E10 训练时 RTC (rtc_pi05.py), 全量微调存档热启动; pi05_lehome_debug_rtc 是它的迷你版
  pi05_lehome_full_speed  M6 速度条件化 (指令里写速度), 全量微调存档热启动
多卡: 每张卡一个进程 (jax.distributed), 不能单进程多卡 —— 节点 65 卡间 P2P 是坏的, 卡间直拷静默出错、NCCL 挂死
  (troubleshooting #43)。train_t3_pi05.sh 按 N_GPU 起进程, 设 T3_DIST_NPROC / T3_DIST_RANK / T3_DIST_ADDR 和 NCCL_P2P_DISABLE=1。

用法 (cgy_openpi_train, 在 openpi 仓库根目录下):
  python fm/policies/openpi_lehome.py norm_stats --config pi05_lehome_lora
  python fm/policies/openpi_lehome.py train --config pi05_lehome_lora --exp_name run1 [--overwrite | --resume] [--num_train_steps N]
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import pathlib
import sys

import einops
import numpy as np

OP = os.environ.get("OPENPI_REPO", os.path.join(os.environ.get("THIRD_PARTY", ""), "openpi"))
sys.path.insert(0, os.path.join(OP, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # rtc_pi05 (python -I 不会自动加脚本所在目录)

from openpi import transforms as _transforms  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.models import pi0_config  # noqa: E402
from openpi.shared import nnx_utils  # noqa: E402
from openpi.training import config as _config  # noqa: E402
from openpi.training import optimizer as _optimizer  # noqa: E402
from openpi.training import weight_loaders  # noqa: E402

RUNS_T3 = os.path.join(os.environ.get("RUNS", "."), "fast_manipulation", "openpi")
REPO_ID = "lehome/four_types_merged"
ACTION_DIM = 12


def _image(x) -> np.ndarray:
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.floating):
        x = (255 * x).astype(np.uint8)
    if x.shape[0] == 3:
        x = einops.rearrange(x, "c h w -> h w c")
    return x


@dataclasses.dataclass(frozen=True)
class LeHomeInputs(_transforms.DataTransformFn):
    """训练和推理共用: 把 (repack 之后的) LeHome 观测接到 π0.5 的三个图像槽和状态上。"""

    def __call__(self, data: dict) -> dict:
        out = {
            "state": np.asarray(data["observation/state"], dtype=np.float32),
            "image": {
                "base_0_rgb": _image(data["observation/top_rgb"]),
                "left_wrist_0_rgb": _image(data["observation/left_rgb"]),
                "right_wrist_0_rgb": _image(data["observation/right_rgb"]),
            },
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.True_},
        }
        if "actions" in data:
            out["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            out["prompt"] = data["prompt"]
        return out


@dataclasses.dataclass(frozen=True)
class LeHomeOutputs(_transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :ACTION_DIM])}


@dataclasses.dataclass(frozen=True)
class LeRobotLeHomeDataConfig(_config.DataConfigFactory):
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        repack = _transforms.Group(inputs=[_transforms.RepackTransform({
            "observation/top_rgb": "observation.images.top_rgb",
            "observation/left_rgb": "observation.images.left_rgb",
            "observation/right_rgb": "observation.images.right_rgb",
            "observation/state": "observation.state",
            "actions": "action",
            "prompt": "prompt",
        })])
        mask = _transforms.make_bool_mask(5, -1, 5, -1)  # 每臂 5 个关节用相对动作, 夹爪用绝对值
        data_tf = _transforms.Group(inputs=[LeHomeInputs()], outputs=[LeHomeOutputs()]).push(
            inputs=[_transforms.DeltaActions(mask)], outputs=[_transforms.AbsoluteActions(mask)])
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack,
            data_transforms=data_tf,
            model_transforms=_config.ModelTransformFactory()(model_config),
            action_sequence_keys=("action",),  # 数据集里的键名 (repack 之前)
        )


def make_configs() -> list:
    base = dict(
        data=LeRobotLeHomeDataConfig(repo_id=REPO_ID, base_config=_config.DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        assets_base_dir=os.path.join(RUNS_T3, "assets"),
        checkpoint_base_dir=os.path.join(RUNS_T3, "checkpoints"),
        batch_size=32,
        num_train_steps=30_000,
        save_interval=2_500,
        keep_period=5_000,
        num_workers=8,
    )
    lora_model = pi0_config.Pi0Config(pi05=True, action_horizon=50, paligemma_variant="gemma_2b_lora",
                                      action_expert_variant="gemma_300m_lora")
    full_model = pi0_config.Pi0Config(pi05=True, action_horizon=50)
    debug_model = pi0_config.Pi0Config(pi05=True, action_horizon=50, paligemma_variant="dummy", action_expert_variant="dummy")
    from rtc_pi05 import Pi0RTCConfig  # 导入时给 gemma.RMSNorm 打补丁 (向后兼容: 逐样本条件的计算不变)
    rtc_model = Pi0RTCConfig(pi05=True, action_horizon=50)
    debug_rtc_model = Pi0RTCConfig(pi05=True, action_horizon=50, paligemma_variant="dummy", action_expert_variant="dummy")
    debug = dict(base, batch_size=4, num_train_steps=4, save_interval=2, keep_period=None, num_workers=2, log_interval=1,
                 weight_loader=weight_loaders.NoOpWeightLoader(),
                 # 归一化参数借 LoRA 配置的 (同一份数据)
                 data=LeRobotLeHomeDataConfig(repo_id=REPO_ID, base_config=_config.DataConfig(prompt_from_task=True),
                                              assets=_config.AssetsConfig(assets_dir=os.path.join(RUNS_T3, "assets", "pi05_lehome_lora"))))
    return [
        _config.TrainConfig(name="pi05_lehome_lora", model=lora_model, freeze_filter=lora_model.get_freeze_filter(),
                            ema_decay=None, **base),
        _config.TrainConfig(name="pi05_lehome_full", model=full_model, ema_decay=0.999, fsdp_devices=2, **base),
        # E9: 和 LoRA 一样, 数据换成"重叠示教"集 (短袖换成左手提前 75% 后重渲染、叠成功的回合; build_t3_e9_data.sh 拼的)
        _config.TrainConfig(name="pi05_lehome_lora_e9", model=lora_model, freeze_filter=lora_model.get_freeze_filter(),
                            ema_decay=None, **dict(base, data=LeRobotLeHomeDataConfig(
                                repo_id="lehome/e9_overlap_mix", base_config=_config.DataConfig(prompt_from_task=True)))),
        _config.TrainConfig(name="pi05_lehome_debug", model=debug_model, freeze_filter=nnx_utils.PathRegex(".*img.*"),
                            ema_decay=None, **debug),
        # E10 训练时 RTC (rtc_pi05.py): 从全量微调最终存档 (3 万步, 144 回合约 70%) 热启动, 2 卡 FSDP, batch 16, 不要 EMA (同全量微调实际跑的设置);
        # 目标换成"给定前 d 个动作, 生成后面的"。新的余弦学习率: 峰值 1e-5 (全量微调是 2.5e-5), 5000 步
        _config.TrainConfig(name="pi05_lehome_full_rtc", model=rtc_model, ema_decay=None, fsdp_devices=2,
                            lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=200, peak_lr=1e-5, decay_steps=5_000,
                                                                       decay_lr=1e-6),
                            **dict(base, batch_size=16, num_train_steps=5_000, save_interval=1_000, keep_period=1_000,
                                   weight_loader=weight_loaders.CheckpointWeightLoader(os.path.join(
                                       RUNS_T3, "checkpoints", "pi05_lehome_full", "full_2gpu_bs16_noema", "29999", "params")))),
        # M6 速度条件化 (Realtime-VLA V2 的思路, fm/m6/time_warp_dataset.py --speeds 1.0,1.5,2.0): 每条示教按 1 / 1.5 / 2 倍
        # 各重采样一条, 指令里写速度; 从全量微调 3 万步热启动, 归一化参数沿用全量微调的 (1 倍的数据和底座完全一样)
        _config.TrainConfig(name="pi05_lehome_full_speed", model=full_model, ema_decay=None, fsdp_devices=2,
                            lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=300, peak_lr=1e-5, decay_steps=8_000,
                                                                       decay_lr=1e-6),
                            **dict(base, data=LeRobotLeHomeDataConfig(repo_id="lehome/m6_speed_mix",
                                                                      base_config=_config.DataConfig(prompt_from_task=True)),
                                   batch_size=16, num_train_steps=8_000, save_interval=2_000, keep_period=2_000,
                                   weight_loader=weight_loaders.CheckpointWeightLoader(os.path.join(
                                       RUNS_T3, "checkpoints", "pi05_lehome_full", "full_2gpu_bs16_noema", "29999", "params")))),
        # M6 示教加速 (DemoSpeedup 的思路, fm/m6/demo_confidence.py + demo_speed_profile.py + time_warp_dataset.py --profile):
        # 底座有把握的段加速 2 倍 (夹爪开合前后保持原速), 指令不变; 从全量微调 3 万步热启动, 归一化参数沿用全量微调的
        _config.TrainConfig(name="pi05_lehome_full_demospeed", model=full_model, ema_decay=None, fsdp_devices=2,
                            lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=300, peak_lr=1e-5, decay_steps=6_000,
                                                                       decay_lr=1e-6),
                            **dict(base, data=LeRobotLeHomeDataConfig(repo_id="lehome/m6_demospeed",
                                                                      base_config=_config.DataConfig(prompt_from_task=True)),
                                   batch_size=16, num_train_steps=6_000, save_interval=2_000, keep_period=2_000,
                                   weight_loader=weight_loaders.CheckpointWeightLoader(os.path.join(
                                       RUNS_T3, "checkpoints", "pi05_lehome_full", "full_2gpu_bs16_noema", "29999", "params")))),
        # M6 强化学习 (奖励加权的自我改进, scripts/build_t3_m6_rl.sh): 速度条件化模型在 2 / 1.5 倍下真实跑出来、叠成功的回合
        # (重复 2 遍) + 原始 1 倍示教; 从速度条件化的最终存档接着训, 学习率再降一半
        _config.TrainConfig(name="pi05_lehome_full_speed_rl", model=full_model, ema_decay=None, fsdp_devices=2,
                            lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=100, peak_lr=5e-6, decay_steps=3_000,
                                                                       decay_lr=5e-7),
                            **dict(base, data=LeRobotLeHomeDataConfig(repo_id="lehome/m6_rl_mix",
                                                                      base_config=_config.DataConfig(prompt_from_task=True)),
                                   batch_size=16, num_train_steps=3_000, save_interval=1_000, keep_period=1_000,
                                   weight_loader=weight_loaders.CheckpointWeightLoader(os.path.join(
                                       RUNS_T3, "checkpoints", "pi05_lehome_full_speed", "m6_speed_from30k", "7999", "params")))),
        # 冒烟 / 单元测试用: 迷你 Gemma 的 RTC 版
        _config.TrainConfig(name="pi05_lehome_debug_rtc", model=debug_rtc_model, freeze_filter=nnx_utils.PathRegex(".*img.*"),
                            ema_decay=None, **debug),
    ]


# ---- E13：示教里的停顿、抖动和多余动作（docs/E13_示教停顿抖动/，数据由 fm/e13/corrupt_demos.py 生成）----
# 存档、归一化参数都放 $RUNS/fast_manipulation/e13/openpi/。训练种子：C2 和各坏数据档都用 E13_SEED，
# 两个基准的 C2b（同一份 C2 数据）都用 E13_SEED_B；以前的干净模型 C 用的是 openpi 默认的 42 —— C 和 C2 的差 = 换种子 + 换流水线的波动。
# 补步数（P10 / P30 / R10）由启动脚本按数据集实际加的帧数传 --num_train_steps，学习率的预热和余弦长度一起按比例拉长。
E13_RUNS = os.path.join(os.environ.get("RUNS", "."), "fast_manipulation", "e13", "openpi")
E13_LEHOME_CONDS = ("C2", "C2b", "P10", "P30", "J1", "J3", "R10")   # C2b: 10-25 用户加, 确认 π0.5 的 J3 比 C2 好是不是重训的波动
E13_LIBERO_CONDS = ("C2", "C2b", "P10", "P30", "J1", "J3", "R10", "J3V", "C2R", "J1V")
E13_SEED, E13_SEED_B = 1313, 2626


@dataclasses.dataclass(frozen=True)
class LeRobotE13LiberoDataConfig(_config.DataConfigFactory):
    """LIBERO（GR00T 官方例子那份 IPEC 数据的格式）：键名和 physical-intelligence/libero 不一样，其余照 openpi 的
    LeRobotLiberoDataConfig（动作本来就是末端增量，不再做 DeltaActions）。注意夹爪是 1 = 开、0 = 合，评测时要换回
    LIBERO 环境的 -1 = 开、+1 = 合（同 GR00T 的 libero_env.py）。"""

    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        from openpi.policies import libero_policy

        repack = _transforms.Group(inputs=[_transforms.RepackTransform({
            "observation/image": "observation.images.image",
            "observation/wrist_image": "observation.images.wrist_image",
            "observation/state": "observation.state",
            "actions": "action",
            "prompt": "prompt",
        })])
        data_tf = _transforms.Group(inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
                                    outputs=[libero_policy.LiberoOutputs()])
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack,
            data_transforms=data_tf,
            model_transforms=_config.ModelTransformFactory()(model_config),
            action_sequence_keys=("action",),
        )


def make_e13_configs() -> list:
    pi05_base = weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params")
    dirs = dict(assets_base_dir=os.path.join(E13_RUNS, "assets"), checkpoint_base_dir=os.path.join(E13_RUNS, "checkpoints"))
    out = []
    # LeHome：和以前的全量微调底座同一套（pi05_base 起，2 卡 FSDP，batch 16，不用 EMA，openpi 默认学习率，3 万步）
    full_model = pi0_config.Pi0Config(pi05=True, action_horizon=50)
    for c in E13_LEHOME_CONDS:
        out.append(_config.TrainConfig(
            name=f"e13_pi05_lehome_{c}", model=full_model, ema_decay=None, fsdp_devices=2,
            seed=E13_SEED_B if c == "C2b" else E13_SEED,
            data=LeRobotLeHomeDataConfig(repo_id=f"e13/lehome_{'C2' if c == 'C2b' else c}",
                                         base_config=_config.DataConfig(prompt_from_task=True)),
            weight_loader=pi05_base, batch_size=16, num_train_steps=30_000, save_interval=2_000, keep_period=None,
            num_workers=8, **dirs))
    # LIBERO：pi05_libero 的模型设置（每块 10 步，状态不离散化，lr 5e-5 预热后基本不降，梯度裁剪 1.0），按 2 卡缩成 batch 16
    # （10-23 冒烟：batch 32 在 2 卡上爆显存）；最多 2.4 万步，平均每条示教被看约 3800 次（官方约 4500）。
    # 预热从官方的 1 万步缩到 2 千步。
    # 存档（10-23 用户定）：所有训练每 2 千步存一次、只留最新的一个（keep_period=None，openpi 的 max_to_keep=1），断了能接着训；
    # 只有 C2（学习曲线）留 4 千步整数倍的。10-23 之前起的 L-pi-C2 / P30 / J3 / R10 还是每 5 千步存一次
    libero_model = pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False)
    for c in E13_LIBERO_CONDS:
        curve = c == "C2"
        out.append(_config.TrainConfig(
            name=f"e13_pi05_libero_{c}", model=libero_model, ema_decay=None, fsdp_devices=2,
            seed=E13_SEED_B if c == "C2b" else E13_SEED,
            data=LeRobotE13LiberoDataConfig(repo_id=f"e13/libero_{'C2' if c == 'C2b' else c}",
                                            base_config=_config.DataConfig(prompt_from_task=True)),
            lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=2_000, peak_lr=5e-5, decay_steps=1_000_000,
                                                       decay_lr=5e-5),
            optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
            weight_loader=pi05_base, batch_size=16, num_train_steps=24_000,
            save_interval=2_000, keep_period=4_000 if curve else None, num_workers=8, **dirs))
    return out


M6_CONFIGS = ("pi05_lehome_full_speed", "pi05_lehome_full_demospeed", "pi05_lehome_full_speed_rl")  # 时间上重采样过的数据集 (timestamp 不等间隔)


def _no_timestamp_check() -> None:
    """M6 的数据集是时间上重采样过的: 相邻两行在原始时间上隔 s 帧, timestamp 写的是原始帧的时间 (视频按它解码),
    不再等间隔。LeRobot 加载时 check_timestamps_sync 要求等间隔, 这里关掉; 动作块按行取 (delta_indices), 不受影响。"""
    from lerobot.common.datasets import lerobot_dataset as _ld

    _ld.check_timestamps_sync = lambda *a, **k: True


def _e14_configs() -> list:
    """E14 传送带叠衣服的配置在 fm/conveyor/openpi_conveyor.py（那边的文件头有说明）。"""
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "conveyor")
    if not os.path.exists(os.path.join(d, "openpi_conveyor.py")):
        return []
    if d not in sys.path:
        sys.path.insert(0, d)
    import openpi_conveyor

    return openpi_conveyor.make_e14_configs(LeRobotLeHomeDataConfig)


def register() -> None:
    # E14 的配置在别的会话里还在改; 那边出错 (语法错、缺依赖) 不能连累 E13 和以前的配置: 只打一行警告, 别的照常注册 (10-24)
    try:
        e14 = _e14_configs()
    except Exception as ex:  # noqa: BLE001
        print(f"[openpi_lehome] !! E14 的配置没注册上（fm/conveyor/openpi_conveyor.py）: {ex!r}", file=sys.stderr)
        e14 = []
    for c in make_configs() + make_e13_configs() + e14:
        if c.name not in _config._CONFIGS_DICT:
            _config._CONFIGS.append(c)
            _config._CONFIGS_DICT[c.name] = c


def _setup_distributed() -> None:
    """多卡: 每张卡一个进程, 各自只看得到自己那张卡; 进程间只走 NCCL 集合通信 (P2P 关掉, 走共享内存)。
    JAX_PLATFORMS=cpu 时用 gloo, 在 CPU 上演练多进程流程。必须在任何 JAX 计算之前调用 (所以在 main 里, 不在模块顶层:
    数据加载的子进程是 spawn 出来的, 会重新 import 本模块)。"""
    n = int(os.environ.get("T3_DIST_NPROC", "1"))
    if n <= 1:
        return
    import jax

    if os.environ.get("JAX_PLATFORMS", "") == "cpu":
        jax.config.update("jax_cpu_collectives_implementation", "gloo")
    jax.distributed.initialize(coordinator_address=os.environ["T3_DIST_ADDR"], num_processes=n,
                               process_id=int(os.environ["T3_DIST_RANK"]), initialization_timeout=600)


def _patch_for_multiprocess(train) -> None:
    """openpi 的 train.py 是给多机 TPU 写的, 但它的 PyTorch 数据加载器不支持多进程; 补三处。"""
    import jax
    from openpi.training import data_loader as _dl

    # 1. TorchDataLoader 一看到多进程就 NotImplementedError。其实每个进程读自己那份 (local batch = batch / 进程数),
    #    再由 make_array_from_process_local_data 拼成全局 batch 就行; 各进程洗牌种子错开, 否则大家读到同样的样本
    init0 = _dl.TorchDataLoader.__init__

    def init(self, *a, **k):
        k["seed"] = k.get("seed", 0) + 1009 * jax.process_index()
        real = jax.process_count
        jax.process_count = lambda: 1
        try:
            init0(self, *a, **k)
        finally:
            jax.process_count = real

    _dl.TorchDataLoader.__init__ = init

    # 2. train.main 把第一个 batch 的几张图取回主机给 wandb (np.array); 多进程时全局数组不能整个取回 -> 取本进程那一份
    class _Np:
        def __getattr__(self, k):
            return getattr(np, k)

        @staticmethod
        def array(x, *a, **k):
            if isinstance(x, jax.Array) and not x.is_fully_addressable:
                x = x.addressable_data(0)
            return np.array(x, *a, **k)

    train.np = _Np()

    # 3. 续训: openpi 只把形状交给 orbax, orbax 就按存档时记下的设备摆放恢复, 换了进程数就对不上 (单卡存的档在
    #    4 进程里恢复, 别的进程看不到 0 号卡, 报 "Array with no addressable shards")。
    #    给抽象状态挂上目标 sharding, 恢复时显式传 restore_args, 让 orbax 按新的摆放读
    import orbax.checkpoint as ocp
    from openpi.shared import array_typing as at
    from openpi.training import checkpoints as _ckpt

    its0 = train.init_train_state

    def init_train_state(config, init_rng, mesh, *, resume):
        shape, shard = its0(config, init_rng, mesh, resume=resume)
        if resume:
            shape = jax.tree.map(lambda s, h: jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=h), shape, shard)
        return shape, shard

    def restore_state(checkpoint_manager, state, data_loader, step=None):
        del data_loader
        with at.disable_typechecking():
            train_state, params = _ckpt._split_params(state)
            params = {"params": params}
            restored = checkpoint_manager.restore(step, args=ocp.args.Composite(
                train_state=ocp.args.PyTreeRestore(
                    item=train_state, restore_args=ocp.checkpoint_utils.construct_restore_args(train_state)),
                params=ocp.args.PyTreeRestore(item=params, restore_args=ocp.checkpoint_utils.construct_restore_args(params))))
        return _ckpt._merge_params(restored["train_state"], restored["params"])

    train.init_train_state = init_train_state
    train._checkpoints.restore_state = restore_state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("norm_stats", "train"))
    ap.add_argument("--config", default="pi05_lehome_lora")
    ap.add_argument("--exp_name", default="run1")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps", type=int, default=None, help="冒烟用: 覆盖训练步数, 存档间隔也改成一半")
    ap.add_argument("--num_train_steps", type=int, default=None,
                    help="正式训练: 改总步数, 余弦退火的终点跟着改 (存档间隔不变); 续训时改它, 学习率会在续训点跳一点")
    ap.add_argument("--max_frames", type=int, default=None, help="norm_stats 只用前多少帧 (冒烟用)")
    ap.add_argument("--batch_size", type=int, default=None, help="覆盖全局 batch (测速用)")
    ap.add_argument("--save_interval", type=int, default=None, help="覆盖存档间隔 (测速用; 最后一步 openpi 总会存)")
    ap.add_argument("--no_ema", action="store_true",
                    help="不要 EMA 副本 (全量微调 2 卡 FSDP 时每卡省约 6.6 GB; 10-18 batch 16 + EMA 在每卡 43 GB 上仍爆显存)")
    ap.add_argument("--stretch", type=float, default=None,
                    help="E13 补步数：总步数、预热、余弦长度都乘这个比例（数据集加帧以后的帧数 / 原帧数）")
    ap.add_argument("--init_from", default=None,
                    help="从这个 params 目录 (如 .../lora_4gpu_20k/19999/params) 热启动: 新实验、新的学习率曲线、优化器状态从零开始")
    args = ap.parse_args()
    register()
    if args.config in M6_CONFIGS:
        _no_timestamp_check()
    if args.cmd == "norm_stats":
        import compute_norm_stats

        compute_norm_stats.main(args.config, max_frames=args.max_frames)
        return
    _setup_distributed()
    import jax
    import train

    if jax.process_count() > 1:
        _patch_for_multiprocess(train)
    # openpi 的 train.py 把 JAX 编译缓存写死在 ~/.cache/jax (共用账号的家目录, 不许写, troubleshooting #42)
    # -> 改到 env.sh 设的 JAX_COMPILATION_CACHE_DIR ($PROJ/.cache/jax)
    _update = jax.config.update

    def _redirect(name, val):
        if name == "jax_compilation_cache_dir" and os.environ.get("JAX_COMPILATION_CACHE_DIR"):
            val = os.environ["JAX_COMPILATION_CACHE_DIR"]
        return _update(name, val)

    jax.config.update = _redirect
    cfg = _config.get_config(args.config)
    if args.config in M6_CONFIGS:
        _no_timestamp_check()
    # 多进程从头训时也按"续训"打开存档目录: 第一个进程建了目录, 后面的进程看到目录已存在会报 FileExistsError;
    # 续训模式下目录空着, openpi 自己会退回从头训
    resume = args.resume or (jax.process_count() > 1 and not args.overwrite)
    cfg = dataclasses.replace(cfg, exp_name=args.exp_name, overwrite=args.overwrite, resume=resume,
                              wandb_enabled=False)
    if args.steps:
        cfg = dataclasses.replace(cfg, num_train_steps=args.steps, save_interval=max(1, args.steps // 2))
    if args.batch_size:
        cfg = dataclasses.replace(cfg, batch_size=args.batch_size)
    if args.save_interval:
        cfg = dataclasses.replace(cfg, save_interval=args.save_interval)
    if args.init_from:
        cfg = dataclasses.replace(cfg, weight_loader=weight_loaders.CheckpointWeightLoader(args.init_from))
    if args.no_ema:
        cfg = dataclasses.replace(cfg, ema_decay=None)
    lr = cfg.lr_schedule
    if cfg.name.startswith("e13_") and (args.num_train_steps or args.stretch):
        # E13：--num_train_steps 是"干净档的步数"，--stretch 是数据集加帧以后的帧数比（补步数）。总步数、预热、
        # 余弦长度都乘 stretch，学习率曲线的形状不变（执行方案第 5 节第 2 条）。LIBERO 的学习率预热以后本来就不降
        # （decay_steps 远大于总步数），只拉长预热
        base = args.num_train_steps or cfg.num_train_steps
        f = args.stretch or 1.0
        steps = int(round(base * f))
        if isinstance(lr, _optimizer.CosineDecaySchedule):
            lr = dataclasses.replace(lr, warmup_steps=int(round(lr.warmup_steps * f)),
                                     decay_steps=lr.decay_steps if lr.decay_steps > 10 * cfg.num_train_steps else steps)
        cfg = dataclasses.replace(cfg, num_train_steps=steps, lr_schedule=lr)
    elif args.num_train_steps:
        cfg = dataclasses.replace(cfg, num_train_steps=args.num_train_steps)
        if isinstance(lr, _optimizer.CosineDecaySchedule) and args.num_train_steps > lr.warmup_steps:
            cfg = dataclasses.replace(cfg, lr_schedule=dataclasses.replace(lr, decay_steps=args.num_train_steps))
    print(f"[openpi_lehome] {cfg.name}/{cfg.exp_name}: {cfg.num_train_steps} 步, batch {cfg.batch_size}, "
          f"学习率 {cfg.lr_schedule}, 存档每 {cfg.save_interval} 步; 进程 {jax.process_index()}/{jax.process_count()}, "
          f"本进程的卡 {jax.local_devices()}", flush=True)
    if jax.process_count() == 1:
        train.main(cfg)
        return
    # 多进程: 一个进程出异常时, 正常退出会卡在 jax.distributed 的退出屏障上 (等别的进程), 别的进程也在集合通信里等它
    # -> 打印异常后立刻 os._exit, 让 train_t3_pi05.sh 看到退出码, 把其它进程一起停掉
    try:
        train.main(cfg)
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    main()
