"""GR00T N1.7 的 LeHome 双臂 SO-101 模态配置 (NEW_EMBODIMENT), 照 Isaac-GR00T examples/SO100/so100_config.py 写。

和 fm/groot/modality.json (同目录, 数据视图的 meta/modality.json 是它的副本) 对应: 状态 / 动作都是 12 维 = 左臂 5 关节 + 左夹爪 + 右臂 5 关节 + 右夹爪;
三路相机: 顶视 + 左右腕部。手臂关节用相对动作 (相对当前状态), 夹爪用绝对动作 —— 和我们的 π0.5
(fm/policies/openpi_lehome.py: 关节 DeltaActions, 夹爪绝对) 一致。动作块 16 步 (GR00T 默认; 30 Hz 下约 0.53 s)。
用法: launch_finetune.py --embodiment-tag NEW_EMBODIMENT --modality-config-path <本文件>
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

ARMS = ["left_arm", "left_gripper", "right_arm", "right_gripper"]
_rel = ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
_abs = ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)

lehome_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["top", "left_wrist", "right_wrist"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=ARMS),
    "action": ModalityConfig(
        delta_indices=list(range(0, 16)),
        modality_keys=ARMS,
        action_configs=[_rel, _abs, _rel, _abs],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}

register_modality_config(lehome_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
