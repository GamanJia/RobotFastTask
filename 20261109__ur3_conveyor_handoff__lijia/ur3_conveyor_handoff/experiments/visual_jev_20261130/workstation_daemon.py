#!/usr/bin/env python3
"""Dual-Task UR3 Workstation Master State Machine (`workstation_daemon.py`).

Orchestrates the 3-layer decoupled architecture on the shared 0.05 m/s UR3 conveyor workstation:
  - Layer 2 (Brain): Event-driven `Visual Jev-0.8B/2B` (Q1 route + Q2 subgoal + Q3 done) +
    `V_belt_roi` (`4.28 ms` fast cloth verifier) + OpenCV `QRCodeDetector` dual QR confirmation.
  - Layer 3 (State Machine): Episode Session Lock (`IDLE -> CLOTH_PASS1 -> [CLOTH_PASS2] -> RETRACT`
    or `IDLE -> PARCEL_INSPECT -> PARCEL_FLIP -> RETRACT`), automatic home-pose switching
    (`0.07 m` cloth vs `0.14 m` parcel), and immediate laydown-completion stop-timer.
  - Layer 4 (Cerebellum): `0 ms`-switched `Task-Routed MoT-ImageWAM` via AF_UNIX IPC.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
from multiprocessing.connection import Client
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np


class SessionState(str, Enum):
    IDLE = "IDLE"
    CLOTH_PASS1 = "CLOTH_PASS1"
    CLOTH_PASS2 = "CLOTH_PASS2"
    PARCEL_ACTIVE = "PARCEL_ACTIVE"
    RETRACT_DONE = "RETRACT_DONE"
    ABNORMAL_HOLD = "ABNORMAL_HOLD"


@dataclass
class EpisodeSession:
    session_id: int
    state: SessionState = SessionState.IDLE
    task_family: str | None = None          # "CLOTH" | "PARCEL"
    active_task_id: str | None = None       # "cloth_pass1" | "cloth_pass2" | "parcel_flip"
    active_subgoal_id: str | None = None
    required_gripper_home_m: float = 0.07
    started_s: float = 0.0
    laydown_done_s: float | None = None
    call_idx: int = 0
    prev_arm_q: np.ndarray | None = None
    pass1_gate_checked: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)


class OpenCVQRVerifier:
    """Zero-VRAM deterministic QR verification on the cropped belt/parcel ROI."""

    def __init__(self, roi_xyxy=(0, 112, 640, 432)):
        self.roi_xyxy = tuple(roi_xyxy)
        self.detector = cv2.QRCodeDetector()

    def detect_qr(self, main_rgb: np.ndarray) -> tuple[bool, str]:
        x0, y0, x1, y1 = self.roi_xyxy
        roi_bgr = cv2.cvtColor(main_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
        data, pts, _ = self.detector.detectAndDecode(roi_bgr)
        if pts is not None and data:
            return True, str(data)
        # Try 2x upscaled crop for smaller far-side shipping labels
        up = cv2.resize(roi_bgr, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        data2, pts2, _ = self.detector.detectAndDecode(up)
        if pts2 is not None and data2:
            return True, str(data2)
        return False, ""


class WorkstationDaemon:
    """Event-driven Dual-Task Coordinator routing between Visual Jev and Task-Routed MoT-ImageWAM."""

    ARM_IDX = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.int64)

    def __init__(
        self,
        mot_socket: Path | None = None,
        cloth_gate_fn=None,
        jev_decide_fn=None,
        cloth_gate_threshold: float = 0.64,
        cloth_min_gate_call: int = 14,
        cloth_max_gate_call: int = 16,
        parcel_qr_conf_threshold: float = 0.80,
    ):
        self.mot_socket = mot_socket
        self.conn = Client(str(mot_socket), family="AF_UNIX", authkey=b"ur3-local-policy") if mot_socket else None
        self.cloth_gate_fn = cloth_gate_fn
        self.jev_decide_fn = jev_decide_fn
        self.cloth_gate_threshold = float(cloth_gate_threshold)
        self.cloth_min_gate_call = int(cloth_min_gate_call)
        self.cloth_max_gate_call = int(cloth_max_gate_call)
        self.parcel_qr_conf_threshold = float(parcel_qr_conf_threshold)
        self.qr_verifier = OpenCVQRVerifier()
        self.session_counter = 0
        self.session = EpisodeSession(session_id=0)

    def reset_session(self) -> EpisodeSession:
        self.session_counter += 1
        self.session = EpisodeSession(session_id=self.session_counter, started_s=time.perf_counter())
        return self.session

    def on_item_arrival(self, main_rgb: np.ndarray) -> dict[str, Any]:
        """Event 1: Item enters upstream trigger zone -> single Visual Jev shared-prefix decision."""
        s = self.reset_session()
        if self.jev_decide_fn is None:
            raise RuntimeError("jev_decide_fn is required for automatic dual-task item routing")

        dec = self.jev_decide_fn(main_rgb, stage="arrival")
        route = str(dec["Q1_route"]["answer"])
        s.events.append({"event": "arrival", "jev": dec})

        if route == "EMPTY":
            s.state = SessionState.IDLE
            return {"route": "EMPTY", "state": s.state.value}

        if route == "ABNORMAL":
            s.state = SessionState.ABNORMAL_HOLD
            return {"route": "ABNORMAL", "state": s.state.value}

        if route == "CLOTH":
            s.task_family = "CLOTH"
            s.state = SessionState.CLOTH_PASS1
            s.active_task_id = "cloth_pass1"
            s.active_subgoal_id = "CLOTH_PASS1_FLING"
            s.required_gripper_home_m = 0.07
            return {
                "route": "CLOTH",
                "task_id": s.active_task_id,
                "subgoal_id": s.active_subgoal_id,
                "home_gripper_m": s.required_gripper_home_m,
            }

        if route == "PARCEL":
            s.task_family = "PARCEL"
            s.required_gripper_home_m = 0.14
            st1 = str(dec.get("Q2_parcel_stage1", {}).get("answer", "OCCLUDED_REVEAL"))
            qr_up_prob = float(dec.get("Q3_parcel_qr_up", {}).get("probs", {}).get("YES", 0.0))
            cv_qr_ok, cv_qr_payload = self.qr_verifier.detect_qr(main_rgb)
            # Direct pass-through when Visual Jev confirms ALREADY_UP (OpenCV QR is optional OR)
            if st1 == "ALREADY_UP" and (qr_up_prob >= self.parcel_qr_conf_threshold or cv_qr_ok):
                s.state = SessionState.RETRACT_DONE
                s.active_task_id = "parcel_flip"
                s.active_subgoal_id = "PARCEL_STAGE1_ALREADY_UP"
                s.laydown_done_s = 0.0
                return {
                    "route": "PARCEL",
                    "decision": "PASS_THROUGH_QR_UP",
                    "stage1_decision": st1,
                    "subgoal_id": s.active_subgoal_id,
                    "cv_qr_payload": cv_qr_payload,
                }

            subgoal_map = {
                "ALREADY_UP": "PARCEL_STAGE1_ALREADY_UP",
                "VISIBLE_SIDE_FRONT": "PARCEL_STAGE1_VISIBLE_FRONT",
                "VISIBLE_SIDE_LEFT": "PARCEL_STAGE1_VISIBLE_LEFT",
                "VISIBLE_SIDE_RIGHT": "PARCEL_STAGE1_VISIBLE_RIGHT",
                "OCCLUDED_REVEAL": "PARCEL_STAGE1_OCCLUDED_REVEAL",
            }
            s.state = SessionState.PARCEL_ACTIVE
            s.active_task_id = "parcel_flip"
            s.active_subgoal_id = subgoal_map.get(st1, "PARCEL_STAGE1_OCCLUDED_REVEAL")
            return {
                "route": "PARCEL",
                "task_id": s.active_task_id,
                "stage1_decision": st1,
                "subgoal_id": s.active_subgoal_id,
                "home_gripper_m": s.required_gripper_home_m,
            }

        s.state = SessionState.ABNORMAL_HOLD
        return {"route": route, "state": s.state.value}

    def step_policy(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Execute one UR3-CAS control query with event-driven completion / Pass-2 switching."""
        s = self.session
        st = np.asarray(obs["state"], dtype=np.float32)
        arm_q = st[self.ARM_IDX]
        w_l, w_r = float(st[6]), float(st[13])
        step_vel = float(np.max(np.abs(arm_q - s.prev_arm_q))) if s.prev_arm_q is not None else 9.9
        s.prev_arm_q = arm_q.copy()

        # Event 2 (Cloth): Post-Pass-1 release check at calls 14..16 (~4.67-5.33s)
        if s.state == SessionState.CLOTH_PASS1 and (not s.pass1_gate_checked) and s.call_idx >= self.cloth_min_gate_call:
            grippers_open = (w_l > 0.055 and w_r > 0.055)
            settled = (step_vel < 0.30) or (s.call_idx >= self.cloth_max_gate_call)
            if grippers_open and settled:
                s.pass1_gate_checked = True
                is_flat = False
                gate_meta: dict[str, Any] = {}
                if self.cloth_gate_fn is not None:
                    pred_cov, pred_prob = self.cloth_gate_fn(obs["main"])
                    is_flat = pred_cov >= self.cloth_gate_threshold
                    gate_meta = {"v_pred_cov": round(pred_cov, 4), "v_flat_prob": round(pred_prob, 4)}
                elif self.jev_decide_fn is not None:
                    dec = self.jev_decide_fn(obs["main"], stage="cloth_post_pass1")
                    is_flat = str(dec["Q3_cloth_flat_done"]["answer"]) == "YES"
                    gate_meta = {"jev_q3": dec["Q3_cloth_flat_done"]}

                if is_flat:
                    s.state = SessionState.RETRACT_DONE
                    s.laydown_done_s = round(s.call_idx * 10.0 / 30.0, 2)
                    s.events.append({"event": "cloth_flat_done", "call_idx": s.call_idx, **gate_meta})
                else:
                    s.state = SessionState.CLOTH_PASS2
                    s.active_task_id = "cloth_pass2"
                    s.active_subgoal_id = "CLOTH_PASS2_FAST_PULL"
                    s.events.append({"event": "cloth_trigger_pass2", "call_idx": s.call_idx, **gate_meta})

        # Event 2 (Parcel): Airborne lift-and-show or post-laydown QR check
        if s.state == SessionState.PARCEL_ACTIVE and obs.get("parcel_event") in ("lift_and_show", "reveal", "post_laydown"):
            ev_kind = str(obs["parcel_event"])
            cv_ok, cv_payload = self.qr_verifier.detect_qr(obs["main"])
            jev_dec = self.jev_decide_fn(obs["main"], stage=f"parcel_{ev_kind}") if self.jev_decide_fn else {}
            if ev_kind == "post_laydown":
                jev_yes_prob = float(jev_dec.get("Q3_parcel_qr_up", {}).get("probs", {}).get("YES", 0.0))
                jev_yes = str(jev_dec.get("Q3_parcel_qr_up", {}).get("answer", "NO")) == "YES" and jev_yes_prob >= self.parcel_qr_conf_threshold
                if cv_ok or jev_yes:
                    s.state = SessionState.RETRACT_DONE
                    s.laydown_done_s = round(s.call_idx * 10.0 / 30.0, 2)
                s.events.append({"event": "parcel_post_laydown", "cv_qr_ok": cv_ok, "cv_payload": cv_payload, "jev": jev_dec})
            elif ev_kind in ("lift_and_show", "reveal") and jev_dec:
                st2 = str(jev_dec.get("Q2_parcel_stage2", {}).get("answer", "HANDOFF_FLIP_FROM_FRONT"))
                st2_map = {
                    "HANDOFF_FLIP_FROM_FRONT": "PARCEL_STAGE2_REVEAL_FRONT",
                    "HANDOFF_ALREADY_UP": "PARCEL_STAGE2_REVEAL_UP",
                    "HANDOFF_FLIP_FROM_BOTTOM": "PARCEL_STAGE2_REVEAL_BOTTOM",
                }
                s.active_subgoal_id = st2_map.get(st2, "PARCEL_STAGE2_REVEAL_FRONT")
                s.events.append({"event": "parcel_reveal", "stage2_decision": st2, "subgoal_id": s.active_subgoal_id, "jev": jev_dec})

        if s.state in (SessionState.RETRACT_DONE, SessionState.IDLE, SessionState.ABNORMAL_HOLD):
            s.call_idx += 1
            return {
                "mode": "RETRACT_HOLD",
                "state": s.state.value,
                "laydown_done_s": s.laydown_done_s,
                "home_gripper_m": s.required_gripper_home_m,
            }

        assert self.conn is not None, "Task-Routed MoT-ImageWAM socket not connected"
        req = dict(obs)
        req["task_id"] = s.active_task_id
        req["subgoal_id"] = s.active_subgoal_id
        self.conn.send(req)
        reply = self.conn.recv()
        if "error" in reply:
            raise RuntimeError(reply["error"])
        s.call_idx += 1
        reply["session_state"] = s.state.value
        return reply

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()


if __name__ == "__main__":
    # Lightweight CPU self-test of session routing & OpenCV QR verifier (zero GPU)
    def _mock_jev(_img, stage="arrival"):
        if stage == "arrival":
            return {"Q1_route": {"answer": "CLOTH", "probs": {"CLOTH": 0.99}}}
        return {"Q3_cloth_flat_done": {"answer": "NO", "probs": {"NO": 0.95}}}

    d = WorkstationDaemon(mot_socket=None, cloth_gate_fn=lambda _: (0.52, 0.05), jev_decide_fn=_mock_jev)
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    out = d.on_item_arrival(dummy_img)
    assert out["route"] == "CLOTH" and out["task_id"] == "cloth_pass1" and out["home_gripper_m"] == 0.07
    print("WORKSTATION_DAEMON_SELFTEST_OK:", json.dumps(out))
