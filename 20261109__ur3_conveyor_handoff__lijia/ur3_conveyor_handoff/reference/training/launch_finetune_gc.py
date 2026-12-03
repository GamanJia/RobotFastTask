"""GR00T N1.7 微调入口的包装: 配置组装照抄 Isaac-GR00T 的 gr00t/experiment/launch_finetune.py (GR00T N1.7 Release, 23ace64),
多两个参数: --gradient-checkpointing (官方的 TrainingConfig 里有, 但 launch_finetune 的命令行没有暴露) 和 --seed (E13)。
不改 GR00T 源码。

为什么要: 10-22 放开视觉 (--tune-visual) 后, 2 卡每卡每次 8 个样本仍然爆显存 (44 GB 占满)。视觉要拿到梯度, 反向传播得穿过
(冻结的) 语言模型那几层, 这几层所有 token 的中间结果都要存着; 梯度检查点只存每层的输入, 反向时重算, 用时间换显存。
用法同官方入口 (torchrun ... fm/groot/launch_finetune_gc.py <官方的参数> --gradient-checkpointing), 见 scripts/train_t3_groot.sh 的 GC=1。
"""

from __future__ import annotations

import dataclasses
import json
import os

import tyro
from gr00t.configs.base_config import get_default_config
from gr00t.configs.finetune_config import FinetuneConfig
from gr00t.experiment.experiment import run
from gr00t.experiment.launch_finetune import load_modality_config


@dataclasses.dataclass
class GcFinetuneConfig(FinetuneConfig):
    gradient_checkpointing: bool = False
    """梯度检查点 (省显存, 每步多算一遍前向)。"""
    seed: int | None = None
    """训练种子 (GR00T 用 config.data.seed 同时给数据采样和 TrainingArguments; 不给就是默认 42)。E13 加的。"""


def reserve_gpu_memory() -> None:
    """GPU_RESERVE_FRAC=0.85: 进程一起来就先把这张卡的显存申请下来、放回 PyTorch 的缓存分配器 (不还给驱动),
    后面加载模型、优化器直接用缓存里的。E13 10-26: 我们的训练刚起、显存还没占满的几分钟里, 别的用户的调度看到卡"空着"
    也派了任务上来, 等 GR00T 慢慢加载到要更多显存时就不够了 (L-gf-J1 在 62 号机上就这样爆显存)。"""
    frac = float(os.environ.get("GPU_RESERVE_FRAC", "0") or 0)
    if frac <= 0:
        return
    import torch

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    free, total = torch.cuda.mem_get_info()
    n = int(min(free * 0.95, total * frac))
    if n > (1 << 30):
        x = torch.empty(n, dtype=torch.uint8, device="cuda")
        del x                       # 只删张量, 不 empty_cache: 显存留在缓存分配器里, nvidia-smi 上这张卡已经占满
        print(f"[launch_finetune_gc] 先占显存 {n / 2**30:.1f} GiB (空闲 {free / 2**30:.1f} / 共 {total / 2**30:.1f} GiB)", flush=True)


if __name__ == "__main__":
    reserve_gpu_memory()
    if "LOGURU_LEVEL" not in os.environ:
        os.environ["LOGURU_LEVEL"] = "INFO"
    ft_config = tyro.cli(GcFinetuneConfig, description=__doc__)
    from gr00t.data.embodiment_tags import EmbodimentTag

    ft_config.embodiment_tag = EmbodimentTag.resolve(ft_config.embodiment_tag)
    embodiment_tag = ft_config.embodiment_tag.value
    if ft_config.modality_config_path is not None:
        load_modality_config(ft_config.modality_config_path)

    # ---- 以下照抄 launch_finetune.py (23ace64) ----
    config = get_default_config().load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": [
                    {
                        "dataset_paths": [ft_config.dataset_path],
                        "mix_ratio": 1.0,
                        "embodiment_tag": embodiment_tag,
                    }
                ],
            }
        }
    )
    config.load_config_path = None
    config.model.tune_llm = ft_config.tune_llm
    config.model.tune_visual = ft_config.tune_visual
    config.model.tune_projector = ft_config.tune_projector
    config.model.tune_diffusion_model = ft_config.tune_diffusion_model
    config.model.state_dropout_prob = ft_config.state_dropout_prob
    config.model.random_rotation_angle = ft_config.random_rotation_angle
    config.model.color_jitter_params = ft_config.color_jitter_params
    if ft_config.extra_augmentation_config:
        config.model.extra_augmentation_config = json.loads(ft_config.extra_augmentation_config)
    else:
        config.model.extra_augmentation_config = None
    config.model.load_bf16 = False
    config.model.reproject_vision = False
    config.model.model_name = "nvidia/Cosmos-Reason2-2B"
    config.model.backbone_trainable_params_fp32 = True
    config.model.use_relative_action = True
    config.training.experiment_name = ft_config.experiment_name
    config.training.start_from_checkpoint = ft_config.base_model_path
    config.training.optim = "adamw_torch"
    config.training.global_batch_size = ft_config.global_batch_size
    config.training.dataloader_num_workers = ft_config.dataloader_num_workers
    config.training.learning_rate = ft_config.learning_rate
    config.training.gradient_accumulation_steps = ft_config.gradient_accumulation_steps
    config.training.output_dir = ft_config.output_dir
    config.training.save_steps = ft_config.save_steps
    config.training.save_total_limit = ft_config.save_total_limit
    config.training.num_gpus = ft_config.num_gpus
    config.training.use_wandb = ft_config.use_wandb
    config.training.max_steps = ft_config.max_steps
    config.training.weight_decay = ft_config.weight_decay
    config.training.warmup_ratio = ft_config.warmup_ratio
    config.training.wandb_project = ft_config.wandb_project
    config.data.shard_size = ft_config.shard_size
    config.data.episode_sampling_rate = ft_config.episode_sampling_rate
    config.data.num_shards_per_epoch = ft_config.num_shards_per_epoch
    config.training.save_only_model = ft_config.save_only_model
    config.training.skip_weight_loading = ft_config.skip_weight_loading
    # ---- 照抄结束; 我们多加的 ----
    config.training.gradient_checkpointing = ft_config.gradient_checkpointing
    if ft_config.seed is not None:
        config.data.seed = ft_config.seed
    run(config)
