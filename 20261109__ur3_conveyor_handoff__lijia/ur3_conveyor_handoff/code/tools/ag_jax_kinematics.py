"""Differentiable copy of the scene's USD-derived UR3/AG CAD midpoint FK."""
import jax
import jax.numpy as jnp


def forward(joints, width, geometry):
    def mm(a, b):
        return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)

    def relative(joint, angle):
        axis = jnp.asarray(joint['axis'])
        x, y, z = axis
        skew = jnp.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        rotation = jnp.eye(3) + jnp.sin(angle)[..., None, None] * skew + (1-jnp.cos(angle))[..., None, None] * mm(skew, skew)
        zero = jnp.zeros(angle.shape + (3,1), joints.dtype)
        upper = jnp.concatenate([rotation, zero], axis=-1)
        bottom = jnp.broadcast_to(jnp.array([0.,0.,0.,1.]), angle.shape + (1,4))
        motion = jnp.concatenate([upper, bottom], axis=-2)
        return mm(mm(jnp.asarray(joint['frame_parent']), motion), jnp.asarray(joint['inverse_frame_child']))

    transform = jnp.broadcast_to(jnp.eye(4), joints.shape[:-1]+(4,4))
    for index, joint in enumerate(geometry['arm_joints']):
        transform = mm(transform, relative(joint, joints[..., index]))
    transform = mm(transform, jnp.asarray(geometry['mount']))
    width = jnp.clip(width, 0., .145)
    # Exact inverse of145mm -2*(64mm*(1-cos(q))+58.2mm*sin(q)).
    radius = jnp.sqrt(.128**2 + .1164**2)
    angle = jnp.arccos((width-.017)/radius) - jnp.arctan2(.1164,.128)
    poses = {geometry['gripper_base']: jnp.broadcast_to(jnp.eye(4), width.shape+(4,4))}
    for joint, q in zip(geometry['gripper_joints'], [angle,-angle,-angle,angle], strict=True):
        poses[joint['child']] = mm(poses[joint['parent']], relative(joint,q))
    points = []
    for pad in geometry['pad_centers']:
        pose = poses[pad['body']]
        points.append(jnp.einsum('...ij,j->...i', pose[..., :3,:3], jnp.asarray(pad['point']), precision=jax.lax.Precision.HIGHEST) + pose[..., :3,3])
    midpoint = (points[0]+points[1])/2
    position = jnp.einsum('...ij,...j->...i', transform[..., :3,:3], midpoint, precision=jax.lax.Precision.HIGHEST) + transform[..., :3,3]
    return transform.at[..., :3,3].set(position)
