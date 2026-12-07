"""Exclude D435i depth components that localize on measured gripper geometry."""
import numpy as np


class GripperEnvelope:
    def __init__(self, guard):
        self.guard = guard
        self.local_boxes = []
        for path, vertices, is_gripper in guard.meshes:
            if is_gripper:
                low, high = vertices.min(axis=0), vertices.max(axis=0)
                self.local_boxes.append((path, .5*(high+low), .5*(high-low)))

    def boxes(self, joint_states):
        guard = self.guard
        boxes = []
        for side, joints in zip(("Left", "Right"), joint_states, strict=True):
            wrist = guard.bases[side]
            for i in range(6):
                wrist = wrist @ guard.arm_fp[i] @ guard._rot4(guard.arm_axes[i], joints[i]) @ guard.arm_ifc[i]
            poses = {guard.gripper_base: wrist @ guard.mount}
            for i in range(4):
                rel = guard.ag_fp[i] @ guard._rot4(guard.ag_axes[i], joints[i+6]) @ guard.ag_ifc[i]
                poses[guard.ag_children[i]] = poses[guard.ag_parents[i]] @ rel
            for path, center, radius in self.local_boxes:
                pose = poses[path]
                world = pose[:3,:3] @ center + pose[:3,3]
                boxes.append((pose[:3,:3], world, radius))
        return boxes


def outside_gripper_distance(point, boxes):
    """Euclidean distance to the union of oriented mesh boxes (zero inside)."""
    return min(np.linalg.norm(np.maximum(np.abs((point-center) @ rotation)-radius,0.))
               for rotation,center,radius in boxes)
