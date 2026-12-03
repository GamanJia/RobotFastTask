"""Pure CPU extension of AG closure by delaying opening in physical time.

The four AG joint targets are [a, -a, -a, a], where larger ``a`` means
more closed. Each side independently takes the maximum closing angle over
its current sample and the previous ``delay_ticks`` physical samples. This
preserves immediate closing to a more closed command and delays monotonic
opening by that many ticks. Brief opening pulses can be suppressed entirely.

This changes only joint columns 6:10, never the six UR3 arm commands. Because
the AG pad midpoint moves with its opening, preserving the arm commands does
NOT promise an unchanged Cartesian fingertip trajectory. No width offset,
force change, robot connection, simulation, or file mutation occurs here.
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np


class GripperReleaseDelay:
    """Filter one [2, 10] expanded joint target per physical simulation tick.

    ``initial_joint_position`` is tick zero. The first ``apply`` call is tick
    one; call exactly once for each subsequent physical tick, including each
    interpolation substep. Do not multiply ``delay_s`` by replay time scale.

    Positive delays are rounded UP to physical ticks (within numerical
    tolerance of an integer). At 90 Hz, 0.3 seconds is exactly 27 ticks.
    ``delay_s=0`` returns the supplied position and velocity values unchanged.
    For enabled filtering, gripper velocities use the finite difference of
    the filtered commands; arm velocities are copied verbatim.
    """

    _SIGNS = np.array([1., -1., -1., 1.])
    _ARM_NAMES = ('left', 'right')

    def __init__(self, initial_joint_position, dt_s: float, delay_s: float):
        self.dt_s = float(dt_s)
        self.delay_s = float(delay_s)
        if not math.isfinite(self.dt_s) or self.dt_s <= 0:
            raise ValueError('dt_s must be finite and positive')
        if not math.isfinite(self.delay_s) or self.delay_s < 0:
            raise ValueError('delay_s must be finite and nonnegative')
        ticks = self.delay_s / self.dt_s
        if not math.isfinite(ticks):
            raise ValueError('Requested delay is outside the finite tick range')
        nearest = round(ticks)
        self.delay_ticks = int(nearest if math.isclose(ticks, nearest, rel_tol=0., abs_tol=1e-10)
                               else math.ceil(ticks))
        self.effective_s = self.delay_ticks * self.dt_s
        initial = self._checked(initial_joint_position, 'initial_joint_position')
        if self.delay_ticks:
            self._check_gripper_pattern(initial)
        self._previous_angle = initial[:, 6].astype(np.float64, copy=True)
        self._queues = [deque([(0, float(value))]) for value in self._previous_angle]
        self.tick = 0
        self.applied_ticks = 0
        self.per_arm_applied_ticks = [0, 0]
        self._maximum_extra_closure = np.zeros(2)
        self._active_windows = [None, None]
        self._finished_windows = []

    @staticmethod
    def _checked(value, label):
        result = np.asarray(value)
        if result.shape != (2, 10) or result.dtype.kind not in 'fiu' or not np.isfinite(result).all():
            raise ValueError(f'{label} must be a finite real [2, 10] array')
        return result

    @classmethod
    def _check_gripper_pattern(cls, q):
        expected = q[:, 6:7] * cls._SIGNS
        if not np.allclose(q[:, 6:10], expected, rtol=0., atol=1e-6):
            raise ValueError('AG targets must follow [angle, -angle, -angle, angle] in columns 6:10')

    def apply(self, q, qd):
        """Return copied filtered targets without changing either input array."""
        desired = self._checked(q, 'q')
        velocity = self._checked(qd, 'qd')
        if self.delay_ticks:
            self._check_gripper_pattern(desired)
        self.tick += 1
        if not self.delay_ticks:
            # In disabled mode preserve even supplied gripper velocities exactly.
            return desired.copy(), velocity.copy()

        filtered = desired.copy() if desired.dtype.kind == 'f' else desired.astype(np.float64)
        filtered_velocity = velocity.copy() if velocity.dtype.kind == 'f' else velocity.astype(np.float64)
        angles = np.empty(2)
        changed_any = False
        for arm, queue in enumerate(self._queues):
            angle = float(desired[arm, 6])
            while queue and queue[-1][1] <= angle:
                queue.pop()
            queue.append((self.tick, angle))
            first_in_window = self.tick-self.delay_ticks
            while queue and queue[0][0] < first_in_window:
                queue.popleft()
            angles[arm] = queue[0][1]
            extra_closure = max(0., angles[arm]-angle)
            self._maximum_extra_closure[arm] = max(self._maximum_extra_closure[arm], extra_closure)
            changed = extra_closure > 1e-12
            if changed:
                changed_any = True
                self.per_arm_applied_ticks[arm] += 1
                if self._active_windows[arm] is None:
                    self._active_windows[arm] = {'arm': self._ARM_NAMES[arm],
                                                 'start_tick': self.tick, 'end_tick': self.tick}
                else:
                    self._active_windows[arm]['end_tick'] = self.tick
            elif self._active_windows[arm] is not None:
                self._finished_windows.append(self._active_windows[arm])
                self._active_windows[arm] = None
        if changed_any:
            self.applied_ticks += 1
        filtered[:, 6:10] = angles[:, None]*self._SIGNS
        # Derive from the actual returned, possibly float32-rounded commands.
        actual_angles = filtered[:, 6].astype(np.float64)
        filtered_velocity[:, 6:10] = ((actual_angles-self._previous_angle)/self.dt_s)[:, None]*self._SIGNS
        self._previous_angle = actual_angles.copy()
        return filtered, filtered_velocity

    @property
    def release_windows(self):
        """Extra-closure intervals, not detected physical grasp/contact events."""
        result = []
        for entry, active in ([(entry, False) for entry in self._finished_windows]
                              + [(entry, True) for entry in self._active_windows if entry is not None]):
            item = dict(entry)
            item.update(start_time_s=item['start_tick']*self.dt_s,
                        end_time_s=item['end_tick']*self.dt_s,
                        affected_tick_count=item['end_tick']-item['start_tick']+1,
                        active_at_last_sample=active)
            result.append(item)
        return sorted(result, key=lambda item: (item['start_tick'], item['arm']))

    def summary(self):
        """Return an independent JSON-serializable snapshot of filter diagnostics."""
        return self.report

    @property
    def report(self):
        return {
            'method': 'Per-side rolling maximum of AG closing angle over current and previous physical ticks',
            'requested_delay_s': self.delay_s, 'dt_s': self.dt_s,
            'delay_ticks': self.delay_ticks, 'effective_delay_s': self.effective_s,
            'quantization': 'Positive delays rounded up to physics ticks; 0.3 s at 90 Hz is 27 ticks',
            'processed_physics_ticks': self.tick, 'applied_ticks': self.applied_ticks,
            'per_arm_applied_ticks': list(self.per_arm_applied_ticks),
            'maximum_extra_closure_angle_rad': self._maximum_extra_closure.tolist(),
            'release_windows': self.release_windows,
            'release_window_semantics': 'Consecutive ticks with extra closure, not segmented grasp/contact events',
            'brief_opening_pulses_may_be_suppressed': True,
            'ur3_six_joint_position_velocity_commands_unchanged': True,
            'additional_opening_distance_offset_m': 0.,
            'cartesian_tcp_invariance_claimed': False,
            'geometry_note': 'AG pad-midpoint position changes with opening; unchanged arm commands do not guarantee unchanged fingertip TCP',
        }
