#!/usr/bin/env python3
"""Standalone real-robot closed-loop controller for V3 Thin Two-Sided Parcels (Soft Bag & Rigid Box).

Matches the exact locked V3 policy wrapper (`cas7` hard + `cas13` soft):
- Visual Jev-2B v2.2 routing (`Q1_route`, `Q2_soft_parcel_stage1`, `Q2_thin_box_stage1`, `Q3_*_qr_up`)
- Pipelined async 30 Hz action chunking with cosine seam blending and delay-proportional lead
- Pure-proprioceptive release state machine (`FACE_DOWN_FLIP` -> `PLACE_DONE_HOLD`)
- Pure-kinematic belt near-edge safety corridor for soft bags (`guard.y0 + 0.098`)
- Mandatory `UR3FKClearanceGuard` belt clearance guard (`hard: 16 mm`, `soft: 22 -> 95 mm` post-release)
- Hard joint-velocity cap (`2.30 rad/s` at 30 Hz)
"""
from __future__ import annotations

import math
from multiprocessing.connection import Client
import time
import numpy as np

JOINTS = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.int64)
GRIPPERS = np.array([6, 13], dtype=np.int64)


class V3ThinParcelController:
    """Drop-in 30 Hz closed-loop wrapper for real UR3 dual-arm conveyor stations."""

    def __init__(
        self,
        jev_socket: str,
        policy_socket: str,
        guard,
        exec_steps: int = 8,
        seam_frames: int = 4,
        max_joint_vel_rad_s: float = 2.30,
        fps: float = 30.0,
    ):
        self.jev = Client(str(jev_socket), family="AF_UNIX", authkey=b"ur3-visual-jev")
        self.policy = Client(str(policy_socket), family="AF_UNIX", authkey=b"ur3-local-policy")
        self.guard = guard
        self.execute = int(exec_steps)
        self.seam_frames = int(seam_frames)
        self.max_joint_vel_rad_s = float(max_joint_vel_rad_s)
        self.fps = float(fps)
        self.reset()

    def reset(self) -> None:
        """Call once before each incoming parcel enters the conveyor work zone."""
        self.pending = None
        self.active = None
        self.commands = None
        self.adopt_frame = -1
        self.next_query = 0
        self.route: str | None = None
        self.branch: str | None = None
        self.subgoal: str | None = None
        self.finished = False
        self.clock: list[dict] = []
        self.next_verify = 120
        self.verifications: list[dict] = []
        self.saw_pinch = False
        self.closed_frames = 0
        self.release_frames = 0

    def query_jev(self, rgb_main: np.ndarray, questions: list[str]) -> dict[str, str]:
        self.jev.send({"rgb": rgb_main, "questions": questions})
        reply = self.jev.recv()
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return {q: v["answer"] for q, v in reply["results"].items()}

    @staticmethod
    def _seam_weights(length: int) -> np.ndarray:
        if length <= 1:
            return np.zeros((length, 1), dtype=np.float32)
        t = np.linspace(0.0, np.pi, length, dtype=np.float32)
        w = 0.5 * (1.0 + np.cos(t))
        w[0] = 1.0
        w[-1] = 0.0
        return w[:, None]

    def _adopt_if_ready(self, frame: int, previous: np.ndarray) -> None:
        if self.pending is None or frame < self.pending[1]:
            return
        obs_frame, ready_frame, actions = self.pending
        self.pending = None
        delay = frame - obs_frame
        lead = max(0, min(2, (delay - 2) // 3)) if self.active is not None else 0
        skip = delay + lead
        if skip >= len(actions):
            if self.active is None:
                new = actions[-1:].copy()
            else:
                return
        else:
            new = actions[skip:].copy()

        if self.active is None:
            prev = np.asarray(previous, dtype=np.float32)
            max_delta = float(np.max(np.abs(new[0, JOINTS] - prev[JOINTS])))
            blend_n = min(len(new), max(self.seam_frames, int(math.ceil(1.65 * max_delta * self.fps / 2.1)) + 1))
            if blend_n > 1:
                w = self._seam_weights(blend_n)
                new[:blend_n, JOINTS] = w * prev[JOINTS][None, :] + (1.0 - w) * new[:blend_n, JOINTS]
                g_n = min(blend_n, 4)
                if g_n > 1:
                    wg = self._seam_weights(g_n)
                    new[:g_n, GRIPPERS] = wg * prev[GRIPPERS][None, :] + (1.0 - wg) * new[:g_n, GRIPPERS]
        else:
            offset = frame - self.adopt_frame
            old = self.commands[offset:] if offset < len(self.commands) else self.commands[-1:]
            overlap = min(len(new), self.seam_frames)
            if overlap > 1:
                if len(old) < overlap:
                    old = np.concatenate((old, np.repeat(old[-1:], overlap - len(old), axis=0)), axis=0)
                w = self._seam_weights(overlap)
                new[:overlap, JOINTS] = w * old[:overlap, JOINTS] + (1.0 - w) * new[:overlap, JOINTS]
                g_ov = min(overlap, 3)
                if g_ov > 1:
                    wg = self._seam_weights(g_ov)
                    new[:g_ov, GRIPPERS] = wg * old[:g_ov, GRIPPERS] + (1.0 - wg) * new[:g_ov, GRIPPERS]

        self.active = (obs_frame, ready_frame)
        self.commands = new
        self.adopt_frame = frame

    def _guard_soft_belt_y(self, actions: np.ndarray) -> tuple[np.ndarray, int]:
        """Pure-kinematic near-edge safety envelope (guard.y0 + 98 mm) for soft bags."""
        if not self.saw_pinch:
            return actions, 0
        g = self.guard
        y_target = float(g.y0) + 0.098
        out = actions.copy()
        n_edit = 0
        h = min(len(out), 24)
        eps = 1e-3
        for t in range(h):
            eff_closed = self.closed_frames + t
            if eff_closed <= 5:
                continue
            ramp = min(1.0, (eff_closed - 5) / 20.0)
            q = out[t, :6].astype(np.float64).copy()
            tail = np.eye(4, dtype=np.float64)
            for i in range(3, 6):
                tail = tail @ g.arm_fp[i] @ g._rot4(g.arm_axes[i], float(q[i])) @ g.arm_ifc[i]
            tail = tail @ g.mount

            def fk3(q3):
                c = g.bases["Left"]
                for i in range(3):
                    c = c @ g.arm_fp[i] @ g._rot4(g.arm_axes[i], float(q3[i])) @ g.arm_ifc[i]
                return (c @ tail)[:3, 3]

            p0 = fk3(q)
            if p0[1] >= y_target:
                continue
            y_des = p0[1] + ramp * (y_target - p0[1])
            target = np.array([p0[0], y_des, p0[2]], dtype=np.float64)
            for _ in range(2):
                p = fk3(q)
                err = target - p
                if abs(err[1]) < 2e-4:
                    break
                J = np.zeros((3, 3), dtype=np.float64)
                for j in range(3):
                    q[j] += eps
                    J[:, j] = (fk3(q) - p) / eps
                    q[j] -= eps
                dq = np.linalg.solve(J.T @ J + 1e-4 * np.eye(3), J.T @ err)
                q[:3] += np.clip(dq, -0.08, 0.08)
            out[t, :6] = q.astype(np.float32)
            n_edit += 1
        return out, n_edit

    def _update_release_state(self, task: str, w_left: float) -> None:
        """Pure-proprioceptive release detection (`FACE_DOWN_FLIP` -> `PLACE_DONE_HOLD`)."""
        if self.branch != "FACE_DOWN_FLIP" or self.subgoal == "PLACE_DONE_HOLD":
            return
        pinch_thr = 0.021 if task == "soft" else 0.048
        hold_thr = 0.024 if task == "soft" else 0.075
        open_thr = 0.026 if task == "soft" else 0.088
        if w_left <= pinch_thr:
            self.saw_pinch = True
        if self.saw_pinch and w_left <= hold_thr:
            self.closed_frames += 1
        elif self.saw_pinch and self.closed_frames >= 25 and w_left >= open_thr:
            self.subgoal = "PLACE_DONE_HOLD"

    def verify(self, main_rgb: np.ndarray, frame: int) -> str:
        key = "Q3_soft_parcel_qr_up" if self.route == "SOFT_PARCEL" else "Q3_parcel_qr_up"
        start = time.perf_counter()
        answer = self.query_jev(main_rgb, [key])[key]
        self.verifications.append(
            {"frame": frame, "answer": answer, "question": key, "request_s": time.perf_counter() - start}
        )
        return answer

    def step(
        self,
        frame: int,
        images: dict[str, np.ndarray],
        state14: np.ndarray,
        previous_cmd14: np.ndarray,
    ) -> np.ndarray:
        """Run one 30 Hz control step.

        Args:
            frame: 0-based frame index for the current parcel episode at 30 Hz.
            images: dict with uint8 RGB arrays `main` (480x640x3), `wrist_left` (240x320x3), `wrist_right` (240x320x3).
            state14: current measured 14-D proprioception [qL0..5 (rad), wL (m), qR0..5 (rad), wR (m)].
            previous_cmd14: previous 14-D command sent to the robot.
        Returns:
            Safe, velocity-capped 14-D target command [qL0..5, wL, qR0..5, wR].
        """
        if self.finished:
            return previous_cmd14
        self._adopt_if_ready(frame, previous_cmd14)
        state = np.asarray(state14, dtype=np.float32)
        w_left = float(state[6])

        if self.route in ("PARCEL", "SOFT_PARCEL"):
            task_now = "soft" if self.route == "SOFT_PARCEL" else "hard"
            self._update_release_state(task_now, w_left)
            if self.subgoal == "PLACE_DONE_HOLD":
                self.release_frames += 1

        if self.pending is None and frame >= self.next_query:
            start = time.perf_counter()
            if self.route is None:
                ans = self.query_jev(
                    images["main"], ["Q1_route", "Q2_soft_parcel_stage1", "Q2_thin_box_stage1"]
                )
                self.route = ans["Q1_route"]
                if self.route not in ("PARCEL", "SOFT_PARCEL"):
                    self.finished = True
                    self.clock.append(
                        {"frame": frame, "route": self.route, "request_s": time.perf_counter() - start}
                    )
                    return previous_cmd14
                key = "Q2_soft_parcel_stage1" if self.route == "SOFT_PARCEL" else "Q2_thin_box_stage1"
                self.branch = ans[key]
                if self.branch not in ("ALREADY_UP", "FACE_DOWN_FLIP"):
                    raise ValueError(f"Unexpected stage-1 decision: {self.branch}")
            if self.subgoal is None:
                self.subgoal = self.branch
            if self.branch == "FACE_DOWN_FLIP" and frame >= self.next_verify:
                if self.verify(images["main"], frame) == "YES":
                    self.subgoal = "PLACE_DONE_HOLD"
                self.next_verify = frame + 24

            task = "soft" if self.route == "SOFT_PARCEL" else "hard"
            self.policy.send({**images, "state": state, "task_id": task, "subgoal_id": self.subgoal})
            response = self.policy.recv()
            if "error" in response:
                raise RuntimeError(response["error"])
            if response["task_id"] != task or response["subgoal_id"] != self.subgoal:
                raise ValueError("Policy routing mismatch")
            a = np.asarray(response["actions"], dtype=np.float32)
            if a.ndim != 2 or a.shape[1] != 14 or not len(a) or not np.isfinite(a).all():
                raise ValueError("Invalid action chunk")

            if task == "soft":
                min_clr = (
                    min(0.095, 0.022 + 0.008 * self.release_frames)
                    if self.subgoal == "PLACE_DONE_HOLD"
                    else 0.022
                )
                a, n_y = self._guard_soft_belt_y(a)
            else:
                min_clr = 0.016
                n_y = 0

            actions, n = self.guard.guard_action_chunk(
                a, min_gripper_clr_m=min_clr, min_link_clr_m=0.012, check_steps=len(a)
            )
            n += n_y
            elapsed = time.perf_counter() - start
            delay = max(1, math.ceil(elapsed * self.fps))
            ready = frame + delay
            self.clock.append(
                {"frame": frame, "request_s": elapsed, "arrival_frame": ready, "guard_edits": n}
            )
            self.pending = (frame, ready, actions)
            self.next_query = max(ready + 2, frame + self.execute)

        if self.commands is not None:
            idx = min(frame - self.adopt_frame, len(self.commands) - 1)
            cmd = self.commands[idx]
            prev = np.asarray(previous_cmd14, dtype=np.float32)
            delta = cmd[JOINTS] - prev[JOINTS]
            max_d = float(np.max(np.abs(delta)))
            limit = self.max_joint_vel_rad_s / self.fps
            if max_d > limit:
                cmd = cmd.copy()
                cmd[JOINTS] = prev[JOINTS] + delta * (limit / max_d)
            return cmd
        return previous_cmd14

    def close(self) -> None:
        self.jev.close()
        self.policy.close()
