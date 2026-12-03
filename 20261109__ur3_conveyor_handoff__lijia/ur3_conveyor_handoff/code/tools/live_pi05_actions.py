"""Synchronous policy actions for the UR3 simulation's existing action executor."""

from multiprocessing.connection import Client
import time

import numpy as np


class GripperCommandFilter:
    def __init__(self, widths, *, rate_limit_m_s=.4):
        self.widths = np.asarray(widths, dtype=np.float32).copy()
        self.closed = self.widths <= .008
        self.max_step_m = rate_limit_m_s / 30

    def update(self, widths):
        widths = np.clip(widths, 0, .145)
        self.closed = np.where(self.closed, widths < .012, widths <= .008)
        targets = np.where(self.closed, .004, widths)
        self.widths += np.clip(targets - self.widths, -self.max_step_m, self.max_step_m)
        return self.widths.copy()


class LivePolicyActions:
    def __init__(self, socket_path, count, observe, initial_joints, joint_limits, *, execute_steps=5,
                 stabilize_gripper=False, initial_gripper_widths=None, action_guard=None,
                 gripper_rate_limit_m_s=.4, noise_seed=None):
        self.connection = Client(str(socket_path), family="AF_UNIX", authkey=b"ur3-local-policy")
        self.count = count
        self.observe = observe
        self.execute_steps = execute_steps
        limits = np.asarray(joint_limits, dtype=np.float32)
        # The IK validator uses float64 bounds. Keep float32 commands strictly
        # inside them when a limit such as pi rounds outward in float32.
        self.joint_limits = np.column_stack([
            np.nextafter(limits[:, 0], np.float32(np.inf)),
            np.nextafter(limits[:, 1], np.float32(-np.inf)),
        ])
        self.previous_joints = np.clip(np.asarray(initial_joints),
                                      self.joint_limits[:, 0], self.joint_limits[:, 1]).copy()
        self.current_index = -1
        self.chunk = None
        self.row = None
        self.records = []
        if (stabilize_gripper or action_guard is not None) and initial_gripper_widths is None:
            raise ValueError("Filtered execution requires the initial gripper openings")
        self.gripper_filter = GripperCommandFilter(initial_gripper_widths, rate_limit_m_s=gripper_rate_limit_m_s) if stabilize_gripper else None
        self.previous_widths = np.asarray(initial_gripper_widths, dtype=np.float32).copy() if initial_gripper_widths is not None else None
        self.action_guard = action_guard
        self.noise_generator = np.random.default_rng(noise_seed) if noise_seed is not None else None

    def __len__(self):
        return self.count

    def __getitem__(self, key):
        index, columns = key
        if index != self.current_index:
            if index != self.current_index + 1:
                raise ValueError("Policy action frames must be requested consecutively")
            query = index % self.execute_steps == 0
            elapsed = 0.0
            if query:
                started = time.perf_counter()
                observation = self.observe()
                if self.noise_generator is not None:
                    observation["_policy_noise"] = self.noise_generator.standard_normal((50, 32)).astype(np.float32)
                self.connection.send(observation)
                if not self.connection.poll(180):
                    raise TimeoutError("Policy inference exceeded 180 seconds")
                reply = self.connection.recv()
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                self.chunk = np.asarray(reply["actions"], dtype=np.float32)
                if self.chunk.shape != (50, 14) or not np.isfinite(self.chunk).all():
                    raise ValueError("Policy returned invalid actions")
                elapsed = time.perf_counter() - started
            raw = self.chunk[index % self.execute_steps].copy()
            self.row = raw.copy()
            widths = np.clip(raw[[6, 13]], 0, .145)
            if self.gripper_filter is not None:
                widths = self.gripper_filter.update(widths)
            for arm in range(2):
                start = arm * 7
                joints = np.clip(raw[start:start + 6], self.joint_limits[:, 0], self.joint_limits[:, 1])
                joints = self.previous_joints[arm] + np.clip(joints - self.previous_joints[arm], -.08, .08)
                width = float(widths[arm])
                if self.action_guard is not None:
                    joints, width = self.action_guard(arm, joints, width,
                                                     self.previous_joints[arm], float(self.previous_widths[arm]))
                joints = np.clip(joints, self.joint_limits[:, 0], self.joint_limits[:, 1])
                self.previous_joints[arm] = joints
                self.row[start:start + 6] = joints
                self.row[start + 6] = width
                if self.previous_widths is not None:
                    self.previous_widths[arm] = width
                if self.gripper_filter is not None:
                    self.gripper_filter.widths[arm] = width
            self.records.append({"frame": index, "queried": query, "inference_wall_s": elapsed,
                                 "raw_action": raw.tolist(), "executed_action": self.row.tolist()})
            self.current_index = index
        return self.row[columns]

    def close(self):
        self.connection.close()
