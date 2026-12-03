"""Isolated diagnostic: translate a free surface cloth through TensorAPI."""
import argparse
import json
from pathlib import Path
import numpy as np
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

p = argparse.ArgumentParser()
p.add_argument('--physics', default='isaacsim_physx')
p.add_argument('--asset', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--translation', type=float, default=.1)
p.add_argument('--velocity-first', action='store_true')
add_launcher_args(p)
p.add_argument('--headless', action='store_true')
a = p.parse_args()
a.enable_cameras, a.require_kit = True, True

with launch_simulation(cfg=PhysicsCfg(), launcher_args=a) as physics_cfg:
    import torch
    import warp as wp
    import isaaclab.sim as sim_utils
    from isaaclab.assets import DeformableObjectCfg
    from isaaclab_physx.sim.schemas import PhysxDeformableBodyPropertiesCfg
    from isaaclab_physx.sim.spawners.materials import PhysxSurfaceDeformableBodyMaterialCfg
    from e15_env import TEACHER
    from pxr import PhysxSchema
    material = json.loads((TEACHER/'meta.json').read_text())['surface_physics_material']

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        dt=1/90, device=a.device, physics=physics_cfg, gravity=(0, 0, -19.62)))
    PhysxSchema.PhysxSceneAPI(sim.stage.GetPrimAtPath(sim.cfg.physics_prim_path)).CreateGpuMaxDeformableSurfaceContactsAttr(8*1048576)
    cfg = DeformableObjectCfg(
        prim_path='/World/Cloth',
        init_state=DeformableObjectCfg.InitialStateCfg(pos=(0, 0, 2)),
        spawn=sim_utils.UsdFileCfg(usd_path=str(a.asset.resolve()),
            physics_material=PhysxSurfaceDeformableBodyMaterialCfg(**material),
            deformable_props=PhysxDeformableBodyPropertiesCfg(
                solver_position_iteration_count=32, self_collision=True,
                linear_damping=.1, max_linear_velocity=-1.0,
                collision_iteration_multiplier=2.0)))
    cloth = cfg.class_type(cfg)
    sim.reset()
    view = cloth.root_view

    def read():
        def array(raw):
            t = raw if isinstance(raw, torch.Tensor) else wp.to_torch(raw)
            return t.reshape(view.count, view.max_simulation_nodes_per_body, 3).cpu().numpy().copy()
        return np.concatenate([array(view.get_simulation_nodal_positions()),
                               array(view.get_simulation_nodal_velocities())], axis=-1)

    results = []
    for mode in ['isaaclab', 'independent_tensor']:
        for _ in range(5):
            sim.step(render=False)
            cloth.update(1/90)
        before = read()
        requested = before.copy()
        requested[..., 0] += a.translation
        requested[..., 3:] = 0
        # Keep all input tensors alive through simulation to exclude an
        # asynchronous input-buffer lifetime problem.
        state = torch.as_tensor(requested, device=sim.device)
        positions = state[..., :3].contiguous()
        velocities = state[..., 3:].contiguous()
        indices = torch.arange(view.count, device=sim.device, dtype=torch.int32)
        if mode == 'isaaclab':
            if a.velocity_first:
                cloth.write_nodal_velocity_to_sim_index(velocities)
                cloth.write_nodal_pos_to_sim_index(positions)
            else:
                cloth.write_nodal_state_to_sim_index(state)
        else:
            def set_positions():
                view.set_simulation_nodal_positions(wp.from_torch(positions, dtype=wp.vec3f), wp.from_torch(indices))
            def set_velocities():
                view.set_simulation_nodal_velocities(wp.from_torch(velocities, dtype=wp.vec3f), wp.from_torch(indices))
            if a.velocity_first:
                set_velocities(); set_positions()
            else:
                set_positions(); set_velocities()
        wp.synchronize()
        immediate = read()
        sim.step(render=False)
        cloth.update(1/90)
        after = read()
        results.append(dict(
            mode=mode,
            velocity_first=a.velocity_first,
            before_mean_position_m=before[..., :3].mean(axis=(0, 1)).tolist(),
            before_mean_velocity_m_s=before[..., 3:].mean(axis=(0, 1)).tolist(),
            immediate_position_max_error_m=float(np.abs(immediate[..., :3]-requested[..., :3]).max()),
            requested_x_translation_m=a.translation,
            actual_next_step_mean_x_translation_m=float((after[..., 0]-before[..., 0]).mean()),
            next_step_mean_position_error_m=float(np.linalg.norm(after[..., :3]-requested[..., :3], axis=-1).mean()),
            next_step_mean_velocity_m_s=after[..., 3:].mean(axis=(0, 1)).tolist(),
        ))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({'asset': str(a.asset), 'results': results}, indent=2)+'\n')
    print(json.dumps(results), flush=True)
