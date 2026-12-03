"""CPU kinematics of the installed UR3/Robotiq USD, with SI units and column transforms."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.spatial.transform import Rotation


JOINT_NAMES = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)
DEFAULT_ASSET = Path(__file__).resolve().parent / "assets/ur3_robotiq.usdc"
HOME_LEFT = np.array([0.35, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
HOME_RIGHT = np.array([2.1, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
BASE_LEFT = np.array([-0.39, -0.30, 0.524])
BASE_RIGHT = np.array([0.39, -0.30, 0.524])


def _vector(value, size, label):
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must contain {size} finite values")
    return array


def _transform(value, label):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{label} must be a finite 4 x 4 transform")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError(f"{label} must use column-vector homogeneous coordinates")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
        raise ValueError(f"{label} must contain a proper orthonormal rotation")
    return matrix.copy()


def _usd_matrix(matrix):
    result = np.asarray(matrix, dtype=float).T.copy()
    result[:3, :3] = Rotation.from_matrix(result[:3, :3]).as_matrix()
    return result


def _joint_frame(joint, side):
    position = getattr(joint, f"GetLocalPos{side}Attr")().Get()
    quaternion = getattr(joint, f"GetLocalRot{side}Attr")().Get()
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat([*quaternion.GetImaginary(), quaternion.GetReal()]).as_matrix()
    matrix[:3, 3] = position
    return matrix


@dataclass(frozen=True)
class IKResult:
    """A failed solution is diagnostic only; callers must not command its joints."""

    success: bool
    joints: np.ndarray
    position_error: float
    orientation_error: float
    reason: str
    evaluations: int
    max_joint_step: float


@dataclass(frozen=True)
class _Joint:
    name: str
    parent: str
    child: str
    frame_parent: np.ndarray
    inverse_frame_child: np.ndarray
    axis: np.ndarray
    gearing: float | None = None
    offset: float = 0.0

    def relative(self, angle):
        motion = np.eye(4)
        motion[:3, :3] = Rotation.from_rotvec(self.axis * angle).as_matrix()
        return self.frame_parent @ motion @ self.inverse_frame_child


class UR3Kinematics:
    """Read USD joint frames once; FK and seeded IK subsequently use only NumPy/SciPy.

    ``forward`` and ``inverse`` use the UR3 base-link coordinate frame. The default
    TCP is the midpoint of the two collision-pad bounding-box centers, following
    the actual Robotiq linkage as its angle changes. Its +Z approaches the object,
    +X closes the fingers and +Y completes the right-handed frame. ``tcp_transform``
    can instead supply a calibrated wrist_3_link-to-TCP transform. This module does
    not perform collision checking, velocity planning or real-robot safety checks.
    """

    def __init__(self, asset=DEFAULT_ASSET, tcp_transform=None):
        from pxr import Usd, UsdGeom, UsdPhysics

        self.asset = Path(asset).resolve()
        stage = Usd.Stage.Open(str(self.asset))
        if stage is None:
            raise ValueError(f"Cannot open UR3 asset: {self.asset}")
        self._tcp_override = None if tcp_transform is None else _transform(tcp_transform, "tcp_transform")
        root = str(stage.GetDefaultPrim().GetPath())
        self._gripper_base = root + "/Gripper/robotiq_base_link"
        self._joints = []
        self._gripper_joints = []
        arm_limits = []
        joint_prims = {prim.GetName(): prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Joint)}

        def read_joint(prim):
            joint = UsdPhysics.Joint(prim)
            parent = joint.GetBody0Rel().GetTargets()
            child = joint.GetBody1Rel().GetTargets()
            if len(parent) != 1 or len(child) != 1:
                raise ValueError(f"Expected two joint bodies: {prim.GetPath()}")
            axis = np.zeros(3)
            if prim.IsA(UsdPhysics.RevoluteJoint):
                axis["XYZ".index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())] = 1.0
            gearing = prim.GetAttribute("physxMimicJoint:rotZ:gearing").Get()
            offset = prim.GetAttribute("physxMimicJoint:rotZ:offset").Get() or 0.0
            return _Joint(
                prim.GetName(), str(parent[0]), str(child[0]),
                _joint_frame(joint, 0), np.linalg.inv(_joint_frame(joint, 1)),
                axis, gearing, np.deg2rad(offset),
            )

        expected_parent = root + "/base_link"
        for name in JOINT_NAMES:
            prim = joint_prims.get(name)
            if not prim or not prim.IsA(UsdPhysics.RevoluteJoint):
                raise ValueError(f"Missing UR3 revolute joint {name}")
            item = read_joint(prim)
            if item.parent != expected_parent:
                raise ValueError(f"Unexpected UR3 chain at {name}: {item.parent}")
            self._joints.append(item)
            expected_parent = item.child
            revolute = UsdPhysics.RevoluteJoint(prim)
            arm_limits.append(np.deg2rad([revolute.GetLowerLimitAttr().Get(), revolute.GetUpperLimitAttr().Get()]))
        self.limits = np.asarray(arm_limits)
        if self.limits.shape != (6, 2) or not np.all(np.isfinite(self.limits)) or np.any(self.limits[:, 0] >= self.limits[:, 1]):
            raise ValueError("The UR3 joint limits must be finite and ordered")
        mount = read_joint(joint_prims["mount_joint"])
        if mount.parent != expected_parent or mount.child != self._gripper_base:
            raise ValueError("Unexpected Robotiq mount bodies")
        self._mount = mount.relative(0.0)
        for prim in stage.Traverse():
            if not str(prim.GetPath()).startswith(root + "/Gripper/") or not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            if prim.GetName() == "mount_joint" or joint.GetExcludeFromArticulationAttr().Get():
                continue
            self._gripper_joints.append(read_joint(prim))
        finger = UsdPhysics.RevoluteJoint(joint_prims["finger_joint"])
        self.finger_limits = np.deg2rad([finger.GetLowerLimitAttr().Get(), finger.GetUpperLimitAttr().Get()])
        self._pad_points = {}
        self._pad_centers = {}
        self._collision_points = {}
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if not str(prim.GetPath()).startswith(root + "/Gripper/") or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                continue
            if not prim.IsA(UsdGeom.Mesh):
                raise ValueError(f"Unsupported Robotiq collider: {prim.GetPath()}")
            body = prim
            while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            if not body:
                raise ValueError(f"Collision mesh has no rigid body: {prim.GetPath()}")
            body_world = np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            mesh_world = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            body_mesh = np.linalg.inv(body_world) @ mesh_world
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            points = points @ body_mesh[:3, :3].T + body_mesh[:3, 3]
            if not len(points) or not np.all(np.isfinite(points)):
                raise ValueError(f"Invalid Robotiq collision points: {prim.GetPath()}")
            self._collision_points.setdefault(str(body.GetPath()), []).append(points)
        if not self._collision_points:
            raise ValueError("No enabled Robotiq collision meshes were found")
        for side in ("left", "right"):
            body_path = root + f"/Gripper/{side}_inner_finger"
            body = stage.GetPrimAtPath(body_path)
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(body_path + "/collisions/mesh_1"))
            if not body or not mesh:
                raise ValueError(f"Missing Robotiq collision pad: {body_path}")
            body_world = _usd_matrix(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            mesh_world = _usd_matrix(UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            body_mesh = np.linalg.inv(body_world) @ mesh_world
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            points = points @ body_mesh[:3, :3].T + body_mesh[:3, 3]
            if not len(points) or not np.all(np.isfinite(points)):
                raise ValueError(f"Invalid collision-pad points: {body_path}")
            self._pad_points[body_path] = points
            self._pad_centers[body_path] = (points.min(axis=0) + points.max(axis=0)) / 2.0
        self.closed_finger_angle = float(self.finger_limits[1])
        if self._pad_gap(self.closed_finger_angle) < 0.0:
            self.closed_finger_angle = float(brentq(self._pad_gap, *self.finger_limits, xtol=1e-12))
        self.gripper_width_limits = np.array([max(0.0, self._pad_gap(self.closed_finger_angle)), self._pad_gap(self.finger_limits[0])])
        widths = np.array([self._pad_gap(angle) for angle in np.linspace(self.finger_limits[0], self.closed_finger_angle, 33)])
        if np.any(np.diff(widths) > 1e-7):
            raise ValueError("Robotiq pad gap is not monotonically decreasing")
        base_world = _usd_matrix(UsdGeom.Xformable(stage.GetPrimAtPath(root + "/base_link")).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        wrist_world = _usd_matrix(UsdGeom.Xformable(stage.GetPrimAtPath(expected_parent)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        authored_wrist = np.linalg.inv(base_world) @ wrist_world
        solved_wrist = self.forward_wrist(np.zeros(6))
        zero_error = float(np.linalg.norm(authored_wrist - solved_wrist))
        if zero_error > 2e-5:
            raise ValueError(f"USD zero-pose FK verification failed: {zero_error}")
        self.calibration = {
            "asset": str(self.asset), "joint_names": list(JOINT_NAMES),
            "asset_sha256": hashlib.sha256(self.asset.read_bytes()).hexdigest(),
            "frame": "UR3 base_link; metres, radians; column-vector transforms",
            "tcp_axes": "+Z=gripper +X approach; +X=gripper +Y closure; +Y=gripper +Z",
            "tcp_position": "Midpoint of collision-pad local-AABB centers transformed through the USD mimic linkage",
            "width_definition": "Left pad minimum Y minus right pad maximum Y, using actual collision mesh vertices in gripper-base coordinates",
            "width_limits_m": self.gripper_width_limits.tolist(),
            "closed_finger_angle_rad": self.closed_finger_angle,
            "usd_zero_pose_matrix_error": zero_error,
            "custom_tcp": self._tcp_override is not None,
            "collision_checking": False,
            "gripper_collision_mesh_count": sum(len(meshes) for meshes in self._collision_points.values()),
        }

    def _gripper_poses(self, finger_angle):
        angle = float(finger_angle)
        if not np.isfinite(angle) or angle < self.finger_limits[0] - 1e-9 or angle > self.finger_limits[1] + 1e-9:
            raise ValueError("finger_angle is outside the USD joint limits")
        poses = {self._gripper_base: np.eye(4)}
        pending = list(self._gripper_joints)
        while pending:
            unresolved = []
            for joint in pending:
                joint_angle = angle if joint.name == "finger_joint" else -joint.gearing * angle - joint.offset if joint.gearing is not None else 0.0
                relative = joint.relative(joint_angle)
                if joint.parent in poses:
                    poses[joint.child] = poses[joint.parent] @ relative
                elif joint.child in poses:
                    poses[joint.parent] = poses[joint.child] @ np.linalg.inv(relative)
                else:
                    unresolved.append(joint)
            if len(unresolved) == len(pending):
                raise ValueError("Disconnected Robotiq joint tree")
            pending = unresolved
        return poses

    def _pad_gap(self, finger_angle):
        poses = self._gripper_poses(finger_angle)
        intervals = {}
        for body_path, points in self._pad_points.items():
            transform = poses[body_path]
            projected = points @ transform[1, :3] + transform[1, 3]
            intervals["left" if "/left_" in body_path else "right"] = (projected.min(), projected.max())
        return float(intervals["left"][0] - intervals["right"][1])

    def gripper_width(self, finger_angle):
        """Return the physical projected pad gap in metres, clamping overlap to zero."""
        return max(0.0, self._pad_gap(finger_angle))

    def gripper_collision_points(self, finger_angle):
        """Return enabled collider vertices in robotiq_base_link coordinates.

        Points follow the ideal USD linkage and retain authored mesh scales.
        Plane extrema are exact for these convex-hull collision meshes, before
        PhysX contact/rest offsets. This is not a mesh/mesh collision detector;
        selecting only vertices inside a table AABB can miss crossing surfaces.
        """
        poses = self._gripper_poses(finger_angle)
        transformed = []
        for body_path, meshes in self._collision_points.items():
            transform = poses[body_path]
            for points in meshes:
                transformed.append(points @ transform[:3, :3].T + transform[:3, 3])
        return np.concatenate(transformed)

    def finger_angle_from_width(self, width, clip=True):
        """Invert the pad gap; clipping is optional and the supported range is public."""
        requested = float(width)
        if not np.isfinite(requested):
            raise ValueError("width must be finite")
        minimum, maximum = self.gripper_width_limits
        if not clip and not minimum - 1e-9 <= requested <= maximum + 1e-9:
            raise ValueError(f"width is outside [{minimum}, {maximum}] metres")
        target = float(np.clip(requested, minimum, maximum))
        if abs(target - maximum) < 1e-10:
            return float(self.finger_limits[0])
        if abs(target - minimum) < 1e-10:
            return self.closed_finger_angle
        return float(brentq(lambda angle: self._pad_gap(angle) - target, self.finger_limits[0], self.closed_finger_angle, xtol=1e-11))

    def tcp_in_gripper(self, finger_angle=0.0):
        """Return robotiq_base_link-to-TCP for independent rigid-body pose checks."""
        if self._tcp_override is not None:
            return np.linalg.inv(self._mount) @ self._tcp_override
        poses = self._gripper_poses(finger_angle)
        centers = [poses[path][:3, :3] @ center + poses[path][:3, 3] for path, center in self._pad_centers.items()]
        transform = np.eye(4)
        transform[:3, :3] = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        transform[:3, 3] = np.mean(centers, axis=0)
        return transform

    def tool_transform(self, finger_angle=0.0):
        """Return wrist_3_link-to-TCP, recalculating the pad midpoint at this opening."""
        return self._mount @ self.tcp_in_gripper(finger_angle)

    def forward_wrist(self, joints):
        """Return base_link-to-wrist_3_link, before the gripper mount and TCP offset."""
        angles = _vector(joints, 6, "joints")
        transform = np.eye(4)
        for joint, angle in zip(self._joints, angles, strict=True):
            transform = transform @ joint.relative(angle)
        return transform

    def forward(self, joints, finger_angle=0.0):
        """Return base_link-to-TCP; FK accepts finite angles without silently clipping."""
        return self.forward_wrist(joints) @ self.tool_transform(finger_angle)

    def inverse(self, target, seed, finger_angle=0.0, position_tolerance=0.001,
                orientation_tolerance=0.01, max_evaluations=120, max_joint_step=None):
        """Solve near the seed and explicitly reject residual, limit or step failures.

        No random restarts or branch flips are performed. The seed is the previous
        commanded/measured arm pose; sequential calls therefore favor continuity.
        An unreachable target returns ``success=False`` rather than a usable action.
        """
        target = _transform(target, "target")
        seed = _vector(seed, 6, "seed")
        if np.any(seed < self.limits[:, 0] - 1e-9) or np.any(seed > self.limits[:, 1] + 1e-9):
            raise ValueError("seed is outside the UR3 joint limits")
        if position_tolerance <= 0 or orientation_tolerance <= 0 or max_evaluations < 1:
            raise ValueError("Tolerances and max_evaluations must be positive")
        if max_joint_step is not None and (not np.isfinite(max_joint_step) or max_joint_step <= 0):
            raise ValueError("max_joint_step must be positive and finite")
        tool = self.tool_transform(finger_angle)

        def errors(angles):
            current = self.forward_wrist(angles) @ tool
            translation = current[:3, 3] - target[:3, 3]
            orientation = Rotation.from_matrix(current[:3, :3] @ target[:3, :3].T).as_rotvec()
            return translation, orientation

        def residual(angles):
            translation, orientation = errors(angles)
            return np.concatenate((translation, orientation * 0.15))

        solution = least_squares(
            residual, np.clip(seed, self.limits[:, 0], self.limits[:, 1]),
            bounds=(self.limits[:, 0], self.limits[:, 1]), max_nfev=int(max_evaluations),
            ftol=1e-10, xtol=1e-10, gtol=1e-10,
        )
        angles = solution.x.copy()
        for index, angle in enumerate(angles):
            equivalent = angle + 2.0 * np.pi * np.arange(-2, 3)
            equivalent = equivalent[(equivalent >= self.limits[index, 0] - 1e-9) & (equivalent <= self.limits[index, 1] + 1e-9)]
            angles[index] = equivalent[np.argmin(np.abs(equivalent - seed[index]))]
        translation, orientation = errors(angles)
        position_error = float(np.linalg.norm(translation))
        orientation_error = float(np.linalg.norm(orientation))
        step = float(np.max(np.abs(angles - seed)))
        reasons = []
        if position_error > position_tolerance:
            reasons.append("position_residual")
        if orientation_error > orientation_tolerance:
            reasons.append("orientation_residual")
        if max_joint_step is not None and step > max_joint_step:
            reasons.append("joint_step_limit")
        if not np.all(np.isfinite(angles)) or np.any(angles < self.limits[:, 0] - 1e-8) or np.any(angles > self.limits[:, 1] + 1e-8):
            reasons.append("joint_limits_or_nonfinite")
        return IKResult(not reasons, angles, position_error, orientation_error,
                        ",".join(reasons) if reasons else "converged", int(solution.nfev), step)
