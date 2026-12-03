"""Gripper-to-belt geometry using the authored colliders and measured body poses."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


class GripperClearance:
    def __init__(self, kin, arms, conveyor):
        from pxr import Usd, UsdGeom, UsdPhysics

        self.kin = kin
        self.arms = arms
        self.center = np.asarray(conveyor["position_world_m"][:2], float)
        self.half_size = np.array([conveyor["length_m"], conveyor["belt_width_m"]]) / 2
        self.top = conveyor["position_world_m"][2] + conveyor["belt_top_height_above_table_m"]
        self.meshes = []
        stage = Usd.Stage.Open(str(kin.asset))
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if "/AG105145/" not in str(prim.GetPath()) or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                continue
            body = prim
            while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            body_world = np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            mesh_world = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            local = np.linalg.inv(body_world) @ mesh_world
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
            points = points @ local[:3, :3].T + local[:3, 3]
            points = points[ConvexHull(points).vertices]
            self.meshes.append((str(body.GetPath()), points))
        if not self.meshes:
            raise ValueError("No enabled AG collision geometry found")
        self.body_indices = [
            {path: arm.find_bodies(Path(path).name)[0][0] for path, _ in self.meshes}
            for arm in arms
        ]

    @lru_cache(maxsize=128)
    def offsets(self, width):
        from ag_trajectory_retarget import command_width_to_angle

        angle = command_width_to_angle(width)
        poses = {self.kin._gripper_base: np.eye(4)}
        for joint, value in zip(self.kin._ag_joints, [angle, -angle, -angle, angle], strict=True):
            poses[joint.child] = poses[joint.parent] @ joint.relative(value)
        tcp = self.kin.tcp_in_gripper(width)[:3, 3]
        return np.concatenate([
            points @ poses[path][:3, :3].T + poses[path][:3, 3] - tcp
            for path, points in self.meshes
        ])

    def raise_target(self, position, rotation, width, margin):
        position = np.asarray(position, float).copy()
        offsets = self.offsets(round(float(width), 5)) @ rotation.T
        projected = offsets[:, :2] + position[:2]
        inside = np.all(np.abs(projected - self.center) <= self.half_size, axis=1)
        if inside.any():
            position[2] = max(position[2], self.top + margin - float(offsets[inside, 2].min()))
        return position

    def kinematic_clearance(self, base, joints, width, *, xy_padding=0.0):
        tcp = base @ self.kin.forward(joints, width)
        world = self.offsets(round(float(width), 5)) @ tcp[:3, :3].T + tcp[:3, 3]
        inside = np.all(np.abs(world[:, :2] - self.center) <= self.half_size + xy_padding, axis=1)
        return float(world[inside, 2].min() - self.top) if inside.any() else float("inf")

    def measure(self):
        clearances = []
        for arm, indices in zip(self.arms, self.body_indices, strict=True):
            positions = arm.data.body_link_pos_w.torch[0].cpu().numpy()
            rotations = Rotation.from_quat(arm.data.body_link_quat_w.torch[0].cpu().numpy()).as_matrix()
            minimum = float("inf")
            for path, points in self.meshes:
                index = indices[path]
                world = points @ rotations[index].T + positions[index]
                inside = np.all(np.abs(world[:, :2] - self.center) <= self.half_size, axis=1)
                if inside.any():
                    minimum = min(minimum, float(world[inside, 2].min() - self.top))
            clearances.append(minimum)
        return clearances
