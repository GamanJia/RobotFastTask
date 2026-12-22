"""Single-File AG-105-145 Parallel Gripper Hardware Hook for Real-Robot Commissioning.

HOW TO WIRE YOUR LAB'S GRIPPERS (ONLY FILE YOU NEED TO EDIT FOR GRIPPER I/O):
  1. Fill in `connect()`, `read_widths_m()`, `write_widths_m(wl_m, wr_m)`, and `close()`
     below using your lab's Modbus/RS485/URScript/ROS2 AG-105-145 interface.
  2. Units are STRICTLY METERS in [0.000, 0.145] m (0.0 = fully closed, 0.145 = fully open).
  3. Set `GRIPPER_DRIVER_IMPLEMENTED = True` once verified with a manual open/close test.

SAFETY INTERLOCK:
  If `GRIPPER_DRIVER_IMPLEMENTED` is still `False` when `safety.dry_run = false`,
  `UR3RealSenseAdapter` refuses to energize dual-UR3 arm motion so the arms can NEVER
  swing with silently disconnected grippers!
  (To test arms-only without grippers attached, explicitly export ALLOW_DUMMY_GRIPPERS=1.)
"""
from __future__ import annotations

import os

# Flip to True after wiring your real AG-105-145 hardware interface below!
GRIPPER_DRIVER_IMPLEMENTED: bool = False


class AG105GripperDriver:
    """Real AG-105-145 dual parallel-jaw gripper driver template."""

    def __init__(self, left_ip: str = "192.168.1.101", right_ip: str = "192.168.1.102"):
        self.left_ip = left_ip
        self.right_ip = right_ip
        self._last_widths_m: tuple[float, float] = (0.070, 0.070)

    def connect(self) -> None:
        """Open Modbus/RS485/URScript connections to left & right AG-105-145 grippers."""
        # TODO(engineer): Replace with your lab's gripper connection code.
        pass

    def read_widths_m(self) -> tuple[float, float]:
        """Return measured (left_width_m, right_width_m) in meters [0.0, 0.145]."""
        # TODO(engineer): Read actual encoder jaw opening in meters for both grippers.
        return self._last_widths_m

    def write_widths_m(self, width_left_m: float, width_right_m: float) -> None:
        """Command target (width_left_m, width_right_m) in meters [0.0, 0.145]."""
        wl = float(min(max(width_left_m, 0.0), 0.145))
        wr = float(min(max(width_right_m, 0.0), 0.145))
        self._last_widths_m = (wl, wr)
        # TODO(engineer): Send target width commands to left & right AG-105-145 grippers.

    def close(self) -> None:
        """Cleanly release serial/socket handles on shutdown."""
        pass


def allow_dummy_grippers() -> bool:
    return os.environ.get("ALLOW_DUMMY_GRIPPERS", "0").strip() == "1"
