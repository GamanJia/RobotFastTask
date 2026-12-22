"""Hardware Abstraction Layer (HAL) for Dual UR3 + AG-105-145 + Overhead RealSense D435i.

Supports BOTH Static Tabletop (no conveyor, RGB-D aligned depth!) and Moving Conveyor:
  - Aligned RealSense D435i RGB + Depth (`get_overhead_rgbd()`) with pure-RGB fallback.
  - Exact 30 Hz monotonic real-time pacing on `servoJ` (prevents UR3 command flooding!).
  - Live UR3 hardware E-stop & protective-stop polling (`isEmergencyStopped` / `isProtectiveStopped`).
  - Safe `dry_run=True` default lock + zero-motion `ShadowReplayAdapter` for video/image replay.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np

from gripper_driver import AG105GripperDriver, GRIPPER_DRIVER_IMPLEMENTED, allow_dummy_grippers
from workstation_config import WorkstationConfig


class RealRobotAdapter(ABC):
    @abstractmethod
    def get_overhead_rgb(self) -> tuple[np.ndarray, float]:
        """Return (rgb_uint8_HxWx3, wall_timestamp_s)."""

    def get_overhead_rgbd(self) -> tuple[np.ndarray, np.ndarray | None, float]:
        """Return (rgb_uint8_HxWx3, aligned_depth_m_HxW_or_None, wall_timestamp_s)."""
        rgb, ts = self.get_overhead_rgb()
        return rgb, None, ts

    @abstractmethod
    def get_state14(self) -> np.ndarray:
        """Return measured 14D state: [qL(6), wL(1), qR(6), wR(1)] (rad & m)."""

    @abstractmethod
    def send_cmd14(self, cmd14: np.ndarray) -> None:
        """Send 14D absolute joint + gripper width command (rad & m) paced at control_hz."""

    @abstractmethod
    def get_belt_speed(self) -> float:
        """Return current conveyor linear speed in m/s (0.0 for static tabletop)."""

    @abstractmethod
    def is_estopped(self) -> bool:
        """Return True if hardware or software emergency/protective stop is active."""

    @abstractmethod
    def trigger_estop(self, reason: str) -> None:
        """Immediately halt robot motion and latch software E-stop."""


class UR3RealSenseAdapter(RealRobotAdapter):
    """Production template for real dual UR3 (ur_rtde) + AG-105-145 grippers + overhead D435i RGB-D."""

    def __init__(
        self,
        cfg: WorkstationConfig,
        *,
        left_ip: str = "192.168.1.101",
        right_ip: str = "192.168.1.102",
        read_grippers_fn: Callable[[], tuple[float, float]] | None = None,
        write_grippers_fn: Callable[[float, float], None] | None = None,
        read_belt_speed_fn: Callable[[], float] | None = None,
        dry_run: bool | None = None,
        enable_depth: bool = True,
    ):
        self.cfg = cfg
        self.dry_run = cfg.safety.dry_run if dry_run is None else bool(dry_run)
        self._estop = False
        self._gripper_driver: AG105GripperDriver | None = None
        if read_grippers_fn is None or write_grippers_fn is None:
            if not self.dry_run and not GRIPPER_DRIVER_IMPLEMENTED and not allow_dummy_grippers():
                raise RuntimeError(
                    "AG-105-145 gripper driver is not wired! Implement read_widths_m() / write_widths_m() "
                    "and set GRIPPER_DRIVER_IMPLEMENTED = True in deploy/real_robot_online_rl_v1/gripper_driver.py "
                    "before unlocking live UR3 motion (or set ALLOW_DUMMY_GRIPPERS=1 for arms-only testing)."
                )
            self._gripper_driver = AG105GripperDriver(left_ip=left_ip, right_ip=right_ip)
            if not self.dry_run and GRIPPER_DRIVER_IMPLEMENTED:
                self._gripper_driver.connect()
        self._read_grippers = read_grippers_fn or (
            self._gripper_driver.read_widths_m
            if self._gripper_driver is not None
            else (lambda: (cfg.robot.home_width_cloth_m, cfg.robot.home_width_cloth_m))
        )
        self._write_grippers = write_grippers_fn or (
            self._gripper_driver.write_widths_m if self._gripper_driver is not None else (lambda wl, wr: None)
        )
        self._read_belt_speed = read_belt_speed_fn or (lambda: float(cfg.belt.speed_m_s))
        self._last_cmd14 = cfg.home_cmd14("cloth")
        self._next_servo_t: float | None = None
        self._enable_depth = bool(enable_depth)
        self._depth_scale = 0.001
        self._align = None

        import pyrealsense2 as rs
        self._rs_pipe = rs.pipeline()
        rcfg = rs.config()
        rcfg.enable_stream(rs.stream.color, cfg.camera.width, cfg.camera.height, rs.format.rgb8, int(cfg.safety.control_hz))
        if self._enable_depth:
            try:
                rcfg.enable_stream(rs.stream.depth, cfg.camera.width, cfg.camera.height, rs.format.z16, int(cfg.safety.control_hz))
                profile = self._rs_pipe.start(rcfg)
                self._depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
                self._align = rs.align(rs.stream.color)
            except Exception:
                self._enable_depth = False
                rcfg = rs.config()
                rcfg.enable_stream(rs.stream.color, cfg.camera.width, cfg.camera.height, rs.format.rgb8, int(cfg.safety.control_hz))
                self._rs_pipe.start(rcfg)
        else:
            self._rs_pipe.start(rcfg)

        if not self.dry_run:
            import rtde_control
            import rtde_receive
            self._rtde_l_rx = rtde_receive.RTDEReceiveInterface(left_ip)
            self._rtde_r_rx = rtde_receive.RTDEReceiveInterface(right_ip)
            self._rtde_l_tx = rtde_control.RTDEControlInterface(left_ip)
            self._rtde_r_tx = rtde_control.RTDEControlInterface(right_ip)
        else:
            self._rtde_l_rx = self._rtde_r_rx = self._rtde_l_tx = self._rtde_r_tx = None

    def get_overhead_rgbd(self) -> tuple[np.ndarray, np.ndarray | None, float]:
        fs = self._rs_pipe.wait_for_frames()
        if self._align is not None:
            fs = self._align.process(fs)
        cf = fs.get_color_frame()
        rgb = np.asanyarray(cf.get_data()).copy()
        depth_m = None
        if self._enable_depth:
            df = fs.get_depth_frame()
            if df:
                depth_m = np.asanyarray(df.get_data()).astype(np.float32) * self._depth_scale
        return rgb, depth_m, time.monotonic()

    def get_overhead_rgb(self) -> tuple[np.ndarray, float]:
        rgb, _, ts = self.get_overhead_rgbd()
        return rgb, ts

    def get_state14(self) -> np.ndarray:
        if self.dry_run or self._rtde_l_rx is None:
            return self._last_cmd14.copy()
        ql = np.asarray(self._rtde_l_rx.getActualQ(), dtype=np.float64)
        qr = np.asarray(self._rtde_r_rx.getActualQ(), dtype=np.float64)
        wl, wr = self._read_grippers()
        return np.array([*ql, float(wl), *qr, float(wr)], dtype=np.float64)

    def send_cmd14(self, cmd14: np.ndarray) -> None:
        c = np.asarray(cmd14, dtype=np.float64).reshape(14)
        self._last_cmd14 = c.copy()
        if self._estop or self.dry_run:
            return
        dt = 1.0 / float(self.cfg.safety.control_hz)
        now = time.monotonic()
        if self._next_servo_t is None or (now - self._next_servo_t) > 3.0 * dt:
            self._next_servo_t = now
        self._rtde_l_tx.servoJ(c[:6].tolist(), 0.0, 0.0, dt, 0.08, 300.0)
        self._rtde_r_tx.servoJ(c[7:13].tolist(), 0.0, 0.0, dt, 0.08, 300.0)
        self._write_grippers(float(c[6]), float(c[13]))
        self._next_servo_t += dt
        rem = self._next_servo_t - time.monotonic()
        if rem > 0.0:
            time.sleep(rem)

    def get_belt_speed(self) -> float:
        return float(self._read_belt_speed())

    def is_estopped(self) -> bool:
        if self._estop:
            return True
        if not self.dry_run and self._rtde_l_rx is not None and self._rtde_r_rx is not None:
            for rx in (self._rtde_l_rx, self._rtde_r_rx):
                try:
                    if rx.isEmergencyStopped() or rx.isProtectiveStopped():
                        self.trigger_estop("Hardware UR3 E-stop / protective stop detected")
                        return True
                except Exception:
                    pass
        return False

    def trigger_estop(self, reason: str) -> None:
        self._estop = True
        self._next_servo_t = None
        print(f"[ESTOP] Software E-stop triggered: {reason}", flush=True)
        if not self.dry_run and self._rtde_l_tx is not None:
            try:
                self._rtde_l_tx.servoStop()
                self._rtde_r_tx.servoStop()
            except Exception:
                pass

    def close(self) -> None:
        if not self.dry_run and self._rtde_l_tx is not None:
            try:
                self._rtde_l_tx.servoStop()
                self._rtde_r_tx.servoStop()
            except Exception:
                pass
        if self._gripper_driver is not None:
            try:
                self._gripper_driver.close()
            except Exception:
                pass
        try:
            self._rs_pipe.stop()
        except Exception:
            pass


class ShadowReplayAdapter(RealRobotAdapter):
    """Safe dry-run adapter that replays recorded RGB/RGB-D frames without energizing real hardware."""

    def __init__(
        self,
        cfg: WorkstationConfig,
        frames_rgb: list[np.ndarray],
        fps: float = 30.0,
        frames_depth_m: list[np.ndarray | None] | None = None,
    ):
        self.cfg = cfg
        self.frames = [np.asarray(f, dtype=np.uint8) for f in frames_rgb]
        self.depth_frames = frames_depth_m if frames_depth_m is not None else [None] * len(self.frames)
        self.fps = float(fps)
        self.idx = 0
        self._state14 = cfg.home_cmd14("cloth")
        self._estop = False
        self.sent_cmds: list[np.ndarray] = []

    @classmethod
    def from_video(cls, cfg: WorkstationConfig, video_path: str | Path, max_frames: int = 900) -> "ShadowReplayAdapter":
        p = Path(video_path)
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
            bgr = cv2.imread(str(p))
            if bgr is None:
                raise RuntimeError(f"Cannot read image: {p}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return cls(cfg, [rgb] * 6, fps=30.0)
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {p}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frames = []
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        return cls(cfg, frames, fps=fps)

    def get_overhead_rgbd(self) -> tuple[np.ndarray, np.ndarray | None, float]:
        i = min(self.idx, len(self.frames) - 1)
        ts = i / self.fps
        if self.idx < len(self.frames) - 1:
            self.idx += 1
        return self.frames[i], self.depth_frames[i], ts

    def get_overhead_rgb(self) -> tuple[np.ndarray, float]:
        rgb, _, ts = self.get_overhead_rgbd()
        return rgb, ts

    def get_state14(self) -> np.ndarray:
        return self._state14.copy()

    def send_cmd14(self, cmd14: np.ndarray) -> None:
        c = np.asarray(cmd14, dtype=np.float64).reshape(14)
        self._state14 = c.copy()
        self.sent_cmds.append(c.copy())
        if self.idx < len(self.frames) - 1:
            self.idx += 1

    def get_belt_speed(self) -> float:
        return float(self.cfg.belt.speed_m_s)

    def is_estopped(self) -> bool:
        return bool(self._estop)

    def trigger_estop(self, reason: str) -> None:
        self._estop = True
        print(f"[SHADOW ESTOP] {reason}", flush=True)
