"""Brake near-belt motion using the measured joint state at each physics step."""
import numpy as np


class MeshBounds:
    """Certify safe samples against enclosing transformed boxes before exact hull tests."""
    def __init__(self, guard):
        self.guard=guard
        centers, radii, self.paths=[], [], []
        for path, points, _ in guard.meshes:
            low, high=points.min(axis=0),points.max(axis=0)
            centers.append((low+high)/2)
            radii.append((high-low)/2)
            self.paths.append(path)
        self.centers=np.array(centers)
        self.radii=np.array(radii)
        # A rigid revolute joint transform is affine in cos(angle) and sin(angle).
        fixed=np.concatenate((guard.arm_fp,guard.ag_fp))
        inverse=np.concatenate((guard.arm_ifc,guard.ag_ifc))
        axes=np.concatenate((guard.arm_axes,guard.ag_axes))
        def transforms(angle):
            return fixed @ np.array([guard._rot4(axis,angle) for axis in axes]) @ inverse
        at_zero, at_pi=transforms(0.),transforms(np.pi)
        self.constant=(at_zero+at_pi)/2
        self.cosine=(at_zero-at_pi)/2
        self.sine=transforms(np.pi/2)-self.constant

    def link_transforms(self, side, angles):
        guard=self.guard
        rel=self.constant+self.cosine*np.cos(angles)[:,:,None,None]+self.sine*np.sin(angles)[:,:,None,None]
        poses={guard.arm_parents[0]:np.broadcast_to(guard.bases[side],(len(angles),4,4))}
        for i,(parent,child) in enumerate(zip(guard.arm_parents,guard.arm_children)):
            poses[child]=poses[parent] @ rel[:,i]
        poses[guard.gripper_base]=poses[guard.arm_children[-1]] @ guard.mount
        for i,(parent,child) in enumerate(zip(guard.ag_parents,guard.ag_children)):
            poses[child]=poses[parent] @ rel[:,6+i]
        return np.stack([poses[path] for path in self.paths],axis=1)

    def all_clear(self, side, states, floor):
        guard=self.guard
        # Width is clipped in the simulator. Fall back to exact FK outside the
        # invertible jaw-angle interval; the original 24 bisections introduce
        # < 1e-7 rad error, covered by the 0.01 mm enclosure below.
        jaw=states[:,6]
        if np.any((jaw<0)|(jaw>.85)) or not np.isfinite(states).all():
            return False
        angles=np.column_stack((states[:,:6],jaw,-jaw,-jaw,jaw))
        transforms=self.link_transforms(side,angles)
        rotation=transforms[:,:,:3,:3]
        centers=(rotation @ self.centers[:,:,None])[...,0]+transforms[:,:,:3,3]
        radii=(np.abs(rotation) @ self.radii[:,:,None])[...,0]+.00001
        low,high=centers-radii,centers+radii
        overlap=(low[:,:,0]<=guard.x1)&(high[:,:,0]>=guard.x0)&(low[:,:,1]<=guard.y1)&(high[:,:,1]>=guard.y0)
        return not np.any(overlap & (low[:,:,2]-guard.belt_top<=floor))

    def articulated_gaps(self,side,angles):
        """Per-frame gripper and arm minima, using four independent measured finger angles."""
        angles=np.asarray(angles,dtype=float)
        if angles.ndim!=2 or angles.shape[1]!=10 or not np.isfinite(angles).all():
            raise ValueError("Expected ten finite joint angles per frame")
        transforms=self.link_transforms(side,angles)
        result=np.full((len(angles),2),np.inf)
        g=self.guard
        for index,(_,vertices,gripper) in enumerate(g.meshes):
            pose=transforms[:,index]
            world=vertices @ pose[:,:3,:3].transpose(0,2,1)+pose[:,None,:3,3]
            low,high=world.min(axis=1),world.max(axis=1)
            over=(low[:,0]<=g.x1)&(high[:,0]>=g.x0)&(low[:,1]<=g.y1)&(high[:,1]>=g.y0)
            column=0 if gripper else 1
            result[over,column]=np.minimum(result[over,column],low[over,2]-g.belt_top)
        return result


def brake_descent(guard, side, q, dq, target, velocity, width_from_angle, floor, dt, bounds=None, *, recover_from_measured=False):
    def gap(state):
        return min(guard.kinematic_gaps(side, state[:6], width_from_angle(float(state[6]))))

    # Use the same three 90 Hz physics steps as the 30 Hz target interpolation.
    if bounds is not None and bounds.all_clear(side,np.array([q,q+dq*dt,q+dq*(2*dt),q+dq*(3*dt),target]),floor):
        return target,velocity,None
    current = gap(q)
    future = min(gap(q + dq * (steps * dt)) for steps in (1, 2, 3))
    commanded = gap(target)
    if min(current, future, commanded) >= floor:
        return target, velocity, None
    # Keep an already rising target when it gives more clearance than a hold.
    # Remove velocity feed-forward and hold finger width while absorbing descent.
    desired = target.copy() if commanded > current else q.copy()
    desired[6:] = q[6:]
    width = width_from_angle(float(q[6]))
    lifted, _ = guard.lift_arm_to_clearance(side, desired[:6], width, floor + .003, floor + .003)
    if np.isfinite(lifted).all():
        delta = lifted - q[:6]
        desired[:6] = q[:6] + delta * min(1., .045 / max(1.e-8, np.max(np.abs(delta))))
    if not np.isfinite(desired).all() or gap(desired) < current:
        desired = q.copy()
    recovery = {}
    if recover_from_measured and current < floor:
        # A higher nominal waypoint can be far away laterally. Scaling its joint delta
        # to the per-step cap can consume the budget before it has raised the fingers.
        old_gap = gap(desired)
        target_gap = floor + .003
        applied = False
        if old_gap < target_gap:
            raised, _ = guard.lift_arm_to_clearance(side, q[:6], width,
                target_gap + floor-current, target_gap + floor-current)
            if np.isfinite(raised).all():
                delta = raised-q[:6]
                candidate = q.copy()
                candidate[:6] += delta*min(1., .045/max(1.e-8, np.max(np.abs(delta))))
                if (gap(candidate) > old_gap+1.e-6 and
                        all(gap(q+fraction*(candidate-q)) >= current for fraction in (1/3,2/3))):
                    desired = candidate
                    applied = True
        final_gap = gap(desired)
        recovery = dict(recovered_from_measured=applied,
                        original_brake_mm=1000*old_gap if np.isfinite(old_gap) else None,
                        applied_brake_mm=1000*final_gap if np.isfinite(final_gap) else None)
    return desired, np.zeros_like(velocity), dict(**recovery,
        current_mm=1000*current if np.isfinite(current) else None,
        projected_mm=1000*future if np.isfinite(future) else None,
        command_mm=1000*commanded if np.isfinite(commanded) else None)
