"""CPU SO-ARM101 kinematics matching the pinned LeHome simulation USD.

Transforms multiply column vectors; distances are metres and joint angles are
radians. Canonical TCP +Z points along the fingers and +X is the closing axis.
The TCP origin follows the midpoint of corresponding inner finger reference
points. This differs from LeHome's fixed gripper_frame_link on one finger.
"""

from pathlib import Path

import numpy as np


JOINT_NAMES = (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
)
HOME = np.array((-1.1363, 0.0, 0.0, 0.0, 0.0, 0.0,
                 1.1363, 0.0, 0.0, 0.0, 0.0, 0.0))
JOINT_LIMITS = np.deg2rad(np.array((
    (-109.99987030029297, 109.99987030029297),
    (-100.00003814697266, 100.00003814697266),
    (-100.00003814697266, 90.00020599365234),
    (-94.99983215332031, 94.99983215332031),
    (-160.00018310546875, 160.00018310546875),
    (-10.000003814697266, 100.00003814697266),
)))
JOINT_ORIGINS = (
    ((0.0207909, -0.0230745, 0.0948817),
     (8.963205e-7, -0.7071055, -0.7071081, 8.9632374e-7)),
    ((-0.0303992, -0.0182778, -0.0542),
     (0.4999982, -0.5, -0.5, -0.50000185)),
    ((-0.11257, -0.028, 2.46331e-16),
     (0.7071055, -6.378481e-16, -2.3060708e-16, 0.7071081)),
    ((-0.1349, 0.0052, 1.65232e-16),
     (0.7071055, 2.1600662e-15, -1.3619623e-16, -0.7071081)),
    ((0.0, -0.0611, 0.0181),
     (8.631542e-7, 9.2948994e-7, 0.7071081, 0.7071055)),
)
GRIPPER_ORIGIN = (
    (0.0202, 0.0188, -0.0234),
    (0.7071055, 0.7071081, -4.92038e-15, -4.8840093e-15),
)
FIXED_CONTACT = np.array((-0.0079, -0.000218121, -0.0981274))
MOVING_CONTACT_ZERO = np.array((0.0079, -0.000218121, -0.0981274))
CANONICAL_ROTATION = np.diag((-1.0, 1.0, -1.0))
PROVENANCE = {
    "repository": "lehome/asset_challenge",
    "revision": "bea65fd960ad5a1bb3bd3fa77164b28001c08ef9",
    "usd_path": "robots/lerobot/so101_follower_good.usd",
    "usd_sha256": "af8d2f281cff5c3bd3478fbce9341782979ce042872ca2a9a0638934a5bfa46f",
    "urdf_path": "robots/so101_new_calib.urdf",
    "urdf_sha256": "3a65d2d35e68a8d2f0c2cc176d19b884506543c93ba72980145b80abe276022c",
    "joint_order": list(JOINT_NAMES),
    "units": "metres and radians; column-vector homogeneous transforms",
    "tcp_axes": "+Z=gripper -Z approach; +X=gripper -X closure; +Y=gripper +Y",
    "source_base_positions_m": {"left": [-0.23, -0.25, 0.5], "right": [0.23, -0.25, 0.5]},
    "source_base_rotation": "Rz(pi), matching the current SO101 workbench",
    "chain": "Five USD revolute-joint localPos0/localRot0 anchors; all localRot1 are identity.",
    "tool_reference": "URDF gripper_frame_joint translation; exact Ry(pi) canonical tool rotation.",
    "aperture": "Projected gap between fixed inner-face reference and its moving-jaw counterpart.",
    "contact_geometry": "Fixed face x=-0.0079 m; moving jaw inner face x=-0.0123 m in jaw frame.",
    "gripper_direction": "Increasing angle opens; q=0 corresponds to a 0.0158 m projected gap.",
    "calibration_warning": "Official URDF shoulder_pan and wrist_roll origins differ from the simulation USD.",
    "collision_warning": "Aperture is a mesh contact-reference estimate, not capsule collision clearance.",
}


def _transform(position, quaternion_wxyz):
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    quaternion = quaternion / np.linalg.norm(quaternion)
    scalar, axis_x, axis_y, axis_z = quaternion
    transform = np.eye(4)
    transform[:3, :3] = (
        (1 - 2 * (axis_y**2 + axis_z**2), 2 * (axis_x * axis_y - scalar * axis_z),
         2 * (axis_x * axis_z + scalar * axis_y)),
        (2 * (axis_x * axis_y + scalar * axis_z), 1 - 2 * (axis_x**2 + axis_z**2),
         2 * (axis_y * axis_z - scalar * axis_x)),
        (2 * (axis_x * axis_z - scalar * axis_y), 2 * (axis_y * axis_z + scalar * axis_x),
         1 - 2 * (axis_x**2 + axis_y**2)),
    )
    transform[:3, 3] = position
    return transform


def _rotation_z(angle):
    cosine = np.cos(angle)
    sine = np.sin(angle)
    transform = np.eye(4)
    transform[:3, :3] = ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0))
    return transform


def base_transform(side, preset="workbench"):
    """Return world_T_SO101_base for the unchanged LeHome workbench coordinates.

    This uses the actual legacy-asset placement in folding_scene.py: Rz(pi),
    not identity. Tabletop z is 0.5205054 m and garment initial centre is
    (-0.025, 0, 0.63) m. No workspace scaling or UR3 base shift is applied.
    """
    side = side.lower()
    if side not in ("left", "right") or preset != "workbench":
        raise ValueError("Expected side='left'/'right' and preset='workbench'")
    return _transform((-0.23 if side == "left" else 0.23, -0.25, 0.5), (0.0, 0.0, 0.0, 1.0))


class SO101Kinematics:
    """Five arm joints plus one opening joint, in LeHome action order.

    A positive gripper angle opens the SO101 jaws, opposite to Robotiq.
    Five-element inputs use a zero-angle, approximately 15.8 mm aperture.
    Six-element inputs include the opening-dependent midpoint displacement.
    """

    joint_names = JOINT_NAMES
    joint_limits = JOINT_LIMITS
    calibration = PROVENANCE

    def __init__(self):
        self.origins = tuple(_transform(*origin) for origin in JOINT_ORIGINS)
        self.gripper_origin = _transform(*GRIPPER_ORIGIN)
        self.moving_contact = np.linalg.solve(
            self.gripper_origin, np.append(MOVING_CONTACT_ZERO, 1.0),
        )

    def _values(self, joints):
        values = np.asarray(joints, dtype=np.float64)
        if values.shape not in ((5,), (6,)) or not np.isfinite(values).all():
            raise ValueError("SO101 input must contain five or six finite radians")
        return values

    def forward_gripper(self, joints):
        """Return base_T_gripper for the actual USD gripper rigid-body frame."""
        values = self._values(joints)
        transform = np.eye(4)
        for origin, angle in zip(self.origins, values[:5]):
            transform = transform @ origin @ _rotation_z(angle)
        return transform

    def contact_points(self, finger_angle):
        """Return fixed and moving contact references in the gripper body frame."""
        if not np.isfinite(finger_angle):
            raise ValueError("SO101 gripper angle must be finite radians")
        moving = self.gripper_origin @ _rotation_z(float(finger_angle)) @ self.moving_contact
        return FIXED_CONTACT.copy(), moving[:3]

    def opening_width_m(self, finger_angle):
        """Return projected contact-reference gap; reject out-of-limit inputs.

        Near 99.35 degrees the rotating jaw reaches its largest projected
        aperture; the final fraction of a degree is not strictly monotonic.
        The physical gap is therefore not a linear joint-angle mapping.
        """
        if not JOINT_LIMITS[5, 0] - 1e-6 <= finger_angle <= JOINT_LIMITS[5, 1] + 1e-6:
            raise ValueError("SO101 gripper angle exceeds the USD joint limits")
        fixed, moving = self.contact_points(finger_angle)
        return float(max(0.0, moving[0] - fixed[0]))

    def tool_transform(self, finger_angle=0.0):
        """Return gripper_T_TCP with midpoint origin and canonical tool axes."""
        fixed, moving = self.contact_points(finger_angle)
        transform = np.eye(4)
        transform[:3, :3] = CANONICAL_ROTATION
        transform[:3, 3] = (fixed + moving) / 2.0
        return transform

    def gripper_width(self, finger_angle):
        """Return the source aperture estimate in metres for the shared adapter API."""
        return self.opening_width_m(finger_angle)

    def forward(self, joints):
        """Return base_T_TCP for a five- or six-element action in radians."""
        values = self._values(joints)
        angle = float(values[5]) if values.size == 6 else 0.0
        return self.forward_gripper(values) @ self.tool_transform(angle)

    def forward_gripper_frame(self, joints):
        """Return the fixed URDF tool reference using the simulation USD chain."""
        transform = np.eye(4)
        transform[:3, :3] = CANONICAL_ROTATION
        transform[:3, 3] = FIXED_CONTACT
        return self.forward_gripper(joints) @ transform

    def forward_world(self, joints, side, preset="workbench"):
        """Return world_T_TCP without changing the original garment workspace."""
        return base_transform(side, preset) @ self.forward(joints)


def validate_source(asset_path=None):
    """Check constants against the pinned USD on CPU; pxr is validation-only."""
    import hashlib
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    asset_path = Path(asset_path) if asset_path else (
        Path(__file__).resolve().parent / "assets/scene/robots/lerobot/so101_follower_good.usd"
    )
    with asset_path.open("rb") as asset:
        digest = hashlib.file_digest(asset, "sha256").hexdigest()
    if digest != PROVENANCE["usd_sha256"]:
        raise ValueError("SO101 USD differs from the pinned FK source")
    stage = Usd.Stage.Open(str(asset_path))
    root = str(stage.GetDefaultPrim().GetPath())
    solver = SO101Kinematics()
    joints = [UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{root}/joints/{name}"))
              for name in JOINT_NAMES[:5]]
    random = np.random.default_rng(17)
    maximum_error = 0.0
    for sample in range(100):
        angles = random.uniform(JOINT_LIMITS[:5, 0], JOINT_LIMITS[:5, 1])
        usd_transform = Gf.Matrix4d(1.0)
        for joint, angle in zip(joints, angles):
            anchor = Gf.Matrix4d(1.0).SetRotate(Gf.Quatd(joint.GetLocalRot0Attr().Get()).GetNormalized())
            anchor.SetTranslateOnly(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
            rotation = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), np.rad2deg(angle)))
            usd_transform = rotation * anchor * usd_transform
        error = float(np.max(np.abs(solver.forward_gripper(angles) - np.array(usd_transform).T)))
        maximum_error = max(maximum_error, error)
    reference = np.array(UsdGeom.Xformable(stage.GetPrimAtPath(f"{root}/gripper"))
                         .ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    rest_error = float(np.max(np.abs(reference - solver.forward_gripper(np.zeros(5)))))
    if maximum_error > 1e-6 or rest_error > 2e-6:
        raise AssertionError(f"USD FK mismatch: random={maximum_error}, rest={rest_error}")
    widths = {str(degrees): solver.opening_width_m(np.deg2rad(degrees))
              for degrees in (-10, 0, 45, 90, 100)}
    if not 0.002 < widths["-10"] < 0.004 or not widths["0"] < widths["45"] < widths["90"]:
        raise AssertionError(f"SO101 jaw opening direction changed: {widths}")
    if not np.allclose(solver.forward(np.zeros(5)), solver.forward(np.zeros(6))):
        raise AssertionError("Five-joint and six-joint zero-aperture conventions differ")
    return {
        "source_sha256": digest,
        "random_fk_max_error": maximum_error,
        "authored_rest_max_error": rest_error,
        "opening_width_m_by_degrees": widths,
        "home_world_tcp": {side: solver.forward_world(HOME[index * 6:(index + 1) * 6], side).tolist()
                           for index, side in enumerate(("left", "right"))},
    }


if __name__ == "__main__":
    import json
    print(json.dumps(validate_source(), indent=2))
    print("SO101_SOURCE_KINEMATICS_PASS")
