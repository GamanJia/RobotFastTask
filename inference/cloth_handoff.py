"""Read the recorded open-jaw start pose for the cloth recovery demonstration."""
import json

import numpy as np


def load_entry_pose(path):
    pose = json.loads(path.read_text())
    arms = np.array([pose["joints_rad"][arm] for arm in ("Left", "Right")], dtype=np.float32)
    width = float(pose["gripper_width_m"])
    if arms.shape != (2, 6) or not np.isfinite(arms).all() or not .055 < width <= .145:
        raise ValueError(f"Invalid open-jaw entry pose in {path}")
    return np.column_stack((arms, [width, width])).astype(np.float32).reshape(14)
