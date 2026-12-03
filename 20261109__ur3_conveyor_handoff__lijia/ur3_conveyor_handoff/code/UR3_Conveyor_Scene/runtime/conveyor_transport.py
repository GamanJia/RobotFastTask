"""Transport a deformable garment using the belt's physical contact motion."""
from pathlib import Path
import json
import time
import numpy as np


def place_cloth(state, config_path):
    cfg=json.loads(Path(config_path).read_text())['conveyor']
    state=np.asarray(state).copy()
    old_min=state[:,:3].min(0);old_max=state[:,:3].max(0)
    center=(old_min+old_max)/2
    belt=np.asarray(cfg['position_world_m'])
    center_x = belt[0]-.22
    left_margin = cfg.get('cloth_left_edge_margin_m')
    if left_margin is not None:
        left_margin = float(left_margin)
        cloth_length = float(old_max[0]-old_min[0])
        if not np.isfinite(left_margin) or left_margin < 0 or cloth_length+left_margin > cfg['length_m']:
            raise ValueError('Requested cloth left-edge placement does not fit the belt')
        center_x = belt[0]-cfg['length_m']/2+left_margin+cloth_length/2
    delta=np.array([center_x-center[0],belt[1]-center[1],
                    belt[2]+cfg['belt_top_height_above_table_m']+.003-old_min[2]])
    state[:,:3]+=delta
    state[:,3:]=0.
    return state,delta,{'translation_m':delta.tolist(),'initial_velocity_m_s':[0.,0.,0.],
        'dimensions_preserved':True,'bounds_world_m':[state[:,:3].min(0).tolist(),state[:,:3].max(0).tolist()],
        'belt_width_m':cfg['belt_width_m'],'cloth_width_m':float(old_max[1]-old_min[1]),
        'cloth_left_edge_margin_m':left_margin,
        'placement':('Left edge placed at the configured belt-start margin; cloth dimensions preserved'
                     if left_margin is not None else 'Legacy belt placement; center 0.22 m left of belt center; wide sleeves may drape over its sides')}


def tread_poses(belt, distance):
    """Continuous rigid tread poses on the upper, lower and roller paths (xyzw)."""
    n=belt['count']; half=belt['half']; radius=belt['radius']
    straight=2*half; arc=np.pi*radius
    s=(np.arange(n)*belt['perimeter']/n+distance)%belt['perimeter']
    p=np.zeros((n,7),dtype=np.float32)
    for i,t in enumerate(s):
        if t<straight:
            x,z,angle=-half+t,radius,0.
        elif t<straight+arc:
            angle=(t-straight)/radius
            x,z=half+radius*np.sin(angle),radius*np.cos(angle)
        elif t<2*straight+arc:
            x,z,angle=half-(t-straight-arc),-radius,np.pi
        else:
            a=(t-2*straight-arc)/radius
            x,z,angle=-half-radius*np.sin(a),-radius*np.cos(a),np.pi+a
        p[i,:3]=belt['origin']+np.array([x,0,belt['center_z']+z])
        p[i,4]=np.sin(angle/2);p[i,6]=np.cos(angle/2)
    return p


def prepare_belt(stage, config_path, speed):
    from pxr import UsdPhysics,PhysxSchema,Gf,UsdGeom,UsdShade
    from tabletop_additions import tabletop_bounds
    config=json.loads(Path(config_path).read_text())
    cfg=dict(config['conveyor'])
    table_minimum, table_maximum = tabletop_bounds(stage)
    table = {'size_xy_m':(table_maximum[:2]-table_minimum[:2]).tolist(),
             'center_xy_m':((table_maximum[:2]+table_minimum[:2])/2).tolist(),
             'top_height_m':float(table_maximum[2])}
    requested_table = config.get('scene_layout', {}).get('table')
    if requested_table is not None:
        for key in ('size_xy_m', 'center_xy_m', 'top_height_m'):
            requested = np.asarray(requested_table[key], dtype=float)
            actual = np.asarray(table[key])
            if (requested.shape != actual.shape or not np.isfinite(requested).all()
                    or not np.allclose(requested, actual, atol=1e-6, rtol=0)):
                raise ValueError('Configured tabletop differs from actual scene geometry: '+key)
    # The landing detector uses the same physical tabletop checked for placement.
    cfg['tabletop_geometry'] = table
    tread_count = cfg.get('tread_count', 104)
    if isinstance(tread_count, bool) or not isinstance(tread_count, int) or tread_count < 16:
        raise ValueError('conveyor.tread_count must be an integer >= 16')
    top=stage.GetPrimAtPath(cfg['prim_path']+'/Belt/Top')
    if not top:
        raise RuntimeError('Missing conveyor belt collision surface')
    # Deformable surface contacts do not respond to the rigid-contact surface
    # velocity extension here. Use motor-driven rigid tread colliders instead.
    for name in ('Top','Return','LeftWrap','RightWrap'):
        prim=stage.GetPrimAtPath(cfg['prim_path']+'/Belt/'+name)
        UsdGeom.Imageable(prim).MakeInvisible()
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
    half=cfg['length_m']/2-.02
    belt={'config':cfg,'requested_speed':speed,'count':tread_count,'half':half,'radius':.019,
          'center_z':cfg['belt_top_height_above_table_m']-.02,
          'origin':np.asarray(cfg['position_world_m']),
          'perimeter':4*half+2*np.pi*.019}
    if cfg['yaw_degrees']!=0:
        raise ValueError('Conveyor transport currently expects world-X alignment')
    poses=tread_poses(belt,0.)
    mat=UsdShade.Material(stage.GetPrimAtPath(cfg['prim_path']+'/Materials/GreenPVC'))
    for i,pose in enumerate(poses):
        cube=UsdGeom.Cube.Define(stage,cfg['prim_path']+f'/Treads/Tread_{i:03d}')
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pose[:3]-belt['origin']]))
        cube.AddOrientOp().Set(Gf.Quatf(float(pose[6]),Gf.Vec3f(*[float(v) for v in pose[3:6]])))
        cube.AddScaleOp().Set(Gf.Vec3f(belt['perimeter']/belt['count']+.0001,cfg['belt_width_m'],.002))
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim()).CreateKinematicEnabledAttr(False)
        UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(1.)
        rigid=PhysxSchema.PhysxRigidBodyAPI.Apply(cube.GetPrim())
        rigid.CreateDisableGravityAttr(True)
        rigid.CreateLinearDampingAttr(0.)
        rigid.CreateAngularDampingAttr(0.)
        collision=PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
        collision.CreateRestOffsetAttr(0.)
        collision.CreateContactOffsetAttr(.001)
    group=UsdPhysics.CollisionGroup.Define(stage,cfg['prim_path']+'/InternalCollisionGroup')
    group.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(cfg['prim_path'])
    group.CreateFilteredGroupsRel().AddTarget(group.GetPath())
    stage.GetPrimAtPath(cfg['prim_path']).GetAttribute('conveyor:belt_speed_m_s').Set(float(speed))
    return belt


def landing_state(state, cfg):
    """Require the garment body below the belt and actual nodes on the table.

    A hanging sleeve alone must not trigger a reload. Prepared belts carry
    their actual tabletop geometry. Older direct callers retain the original
    1.4 x 1.05 m table centred at (0, .35).
    """
    p=np.asarray(state)[:,:3]
    table=cfg.get('tabletop_geometry', {'size_xy_m':[1.4, 1.05],
        'center_xy_m':[0., .35], 'top_height_m':cfg['position_world_m'][2]})
    table_z=float(table['top_height_m'])
    belt_z=cfg['position_world_m'][2]+cfg['belt_top_height_above_table_m']
    center=np.asarray(table['center_xy_m'], dtype=float)
    half_size=np.asarray(table['size_xy_m'], dtype=float)/2
    within_table=np.all((p[:,:2]>=center-half_size)&(p[:,:2]<=center+half_size),axis=1)
    on_table=within_table&(p[:,2]>=table_z-.005)&(p[:,2]<=table_z+.025)
    below_belt=float(np.mean(p[:,2]<belt_z-.035))
    table_fraction=float(np.mean(on_table))
    return {'landed':below_belt>=.9 and table_fraction>=.1,
            'below_belt_fraction':below_belt,'on_table_fraction':table_fraction}


def run_transport(args, sim, arms, garment, dt, state, placement, belt, apply_target,
                  read_cloth, pixels, rgb, write_json, publish_robot_pose):
    import torch
    import warp as wp
    import imageio.v2 as imageio
    import omni.kit.app
    import omni.physics.tensors as tensors
    from pxr import UsdGeom,Sdf
    speed=float(args.conveyor_speed)
    app=omni.kit.app.get_app()
    output=args.output
    sim.stage.Export(str(output/'conveyor_scene.usdc'))
    write_json(output/'cloth_placement.json',placement)
    imageio.imwrite(output/'conveyor_initial.png',pixels())
    sample_every=9
    samples=[]
    tick=0
    cycle=1
    cycle_tick=0
    max_ticks=int(round(args.transport_seconds/dt))
    video=imageio.get_writer(str(output/'conveyor_transport.mp4'),fps=30,codec='libx264',
        quality=8,macro_block_size=16,ffmpeg_log_level='error',output_params=['-movflags','+faststart'])
    physics=tensors.create_simulation_view('torch')
    view=physics.create_rigid_body_view(belt['config']['prim_path']+'/Treads/Tread_*')
    if view.count!=belt['count']:raise RuntimeError('Incomplete conveyor tread view')
    indices=torch.arange(view.count,device=sim.device,dtype=torch.int32)
    order=np.array([int(p.rsplit('_',1)[1]) for p in view.prim_paths])
    distance=0.
    # Dedicated persistent reset buffers: never alias the asset's readback
    # buffers, which can be refreshed between a setter and the next PhysX step.
    reset_pos=wp.from_torch(torch.tensor(state[None,:,:3],device=sim.device).contiguous())
    reset_vel=wp.from_torch(torch.tensor(state[None,:,3:],device=sim.device).contiguous())
    reset_ids=wp.array([0],dtype=wp.uint32,device=sim.device)
    initial_arm_states=[(arm.data.joint_pos.torch.clone(),arm.data.joint_vel.torch.clone()) for arm in arms]
    landing_samples=0
    reset_events=[]
    reset_reason='manual'
    pending_reset_validation=False
    first_step_reference=None
    controls={'paused':bool(args.start_paused),'reset':False,'auto_reload':bool(args.loop)}
    if args.live:
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport
        source_camera=sim.stage.GetPrimAtPath('/World/Cameras/Replay')
        free_camera=UsdGeom.Camera.Define(sim.stage,'/World/Cameras/InteractiveView').GetPrim()
        for attr in source_camera.GetAttributes():
            value=attr.Get()
            if value is not None:
                free_camera.CreateAttribute(attr.GetName(),attr.GetTypeName(),attr.IsCustom()).Set(value)
        free_camera.CreateAttribute('omni:kit:cameraLock',Sdf.ValueTypeNames.Bool).Set(False)
        viewport=get_active_viewport()
        if viewport:viewport.set_active_camera(str(free_camera.GetPath()))
        window=ui.Window('Conveyor transport',width=400,height=180)
        with window.frame:
            with ui.VStack(spacing=8):
                ui.Label(f'Belt: left -> right | {speed*100:g} cm/s | UR3 holds position')
                label=ui.Label('Preparing cloth')
                def toggle_pause():controls['paused']=not controls['paused']
                def reset_cloth():
                    nonlocal reset_reason
                    reset_reason='manual';controls['reset']=True
                with ui.HStack():
                    ui.Button('Pause / Resume',clicked_fn=toggle_pause)
                    ui.Button('Reload cloth on left',clicked_fn=reset_cloth)
                with ui.HStack():
                    check=ui.CheckBox()
                    check.model.set_value(controls['auto_reload'])
                    check.model.add_value_changed_fn(lambda m:controls.update(auto_reload=m.as_bool))
                    ui.Label('Reload after the garment lands on the table')
    # Caller applies the correct explicit joint order; never actuate raw body order.
    def record():
        current=read_cloth()
        row={'tick':tick,'time_s':tick*dt,'center_world_m':current[:,:3].mean(0).tolist(),
             'bounds_world_m':[current[:,:3].min(0).tolist(),current[:,:3].max(0).tolist()],
             'mean_velocity_m_s':current[:,3:].mean(0).tolist(),
             'landing':landing_state(current,belt['config'])}
        if tick<=max_ticks:samples.append(row)
        return row
    first=record();video.append_data(pixels())
    first_report_saved=False
    def save_report(current):
        displacement=current[:,:3].mean(0)-np.asarray(first['center_world_m'])
        report={'status':'complete','belt_speed_m_s':speed,'duration_s':tick*dt,
            'center_displacement_world_m':displacement.tolist(),
            'physics_transport_method':f"{belt['count']} motor-driven rigid tread colliders on a continuous belt path",
            'tabletop_geometry':belt['config']['tabletop_geometry'],
            'cloth_positions_or_velocities_overwritten_during_motion':False,
            'initial_placement':placement,'samples':samples}
        report['reload_events']=reset_events
        write_json(output/'transport_report.json',report)
        imageio.imwrite(output/'conveyor_final.png',pixels())
        np.savez_compressed(output/'transport_final_state.npz',state=current)
        print('CONVEYOR_TRANSPORT_RESULT '+json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True)
        return report
    try:
        while (args.live or tick<max_ticks) and app.is_running():
            if controls['paused'] and not controls['reset']:
                label.text=f'Paused | pass {cycle}'
                write_json(output/'transport_status.json',{'status':'paused','cycle':cycle,'tick':tick,'belt_speed_m_s':0.})
                while controls['paused'] and not controls['reset'] and app.is_running():
                    sim.render();time.sleep(.005)
                continue
            if controls['reset']:
                # Isaac 6.1's surface cloth setter alone leaves stale solver
                # state at the previous location. Recreate the physics actors
                # from the authored initial scene before restoring the tensors.
                camera_attributes={str(p.GetPath()):{a.GetName():a.Get() for a in p.GetAttributes()
                    if a.GetName().startswith('xformOp')} for p in sim.stage.Traverse() if p.IsA(UsdGeom.Camera)}
                sim.stop();sim.reset()
                for arm,(q,qd) in zip(arms,initial_arm_states):
                    arm.write_joint_position_to_sim_index(position=q)
                    arm.write_joint_velocity_to_sim_index(velocity=qd)
                    arm.update(dt)
                    mass=arm.data.body_mass.torch.to(device=sim.device,dtype=torch.float32)
                    forces=torch.zeros((*mass.shape,3),device=sim.device)
                    forces[...,2]=mass*9.81
                    arm.permanent_wrench_composer.set_forces_and_torques_index(forces=forces,is_global=True)
                physics=tensors.create_simulation_view('torch')
                view=physics.create_rigid_body_view(belt['config']['prim_path']+'/Treads/Tread_*')
                if view.count!=belt['count']:raise RuntimeError('Incomplete conveyor after physics restart')
                indices=torch.arange(view.count,device=sim.device,dtype=torch.int32)
                order=np.array([int(p.rsplit('_',1)[1]) for p in view.prim_paths])
                garment.root_view.set_simulation_nodal_positions(reset_pos,reset_ids)
                garment.root_view.set_simulation_nodal_velocities(reset_vel,reset_ids)
                wp.synchronize_device(sim.device)
                apply_target();publish_robot_pose()
                for path,attrs in camera_attributes.items():
                    for name,value in attrs.items():sim.stage.GetPrimAtPath(path).GetAttribute(name).Set(value)
                if args.live:
                    viewport=get_active_viewport()
                    if viewport:viewport.set_active_camera(str(free_camera.GetPath()))
                garment.update(dt);sim.forward();sim.render()
                error=float(np.max(np.abs(read_cloth()-state)))
                if error>2e-6:raise RuntimeError('Conveyor cloth reload did not restore the initial state')
                cycle+=1;cycle_tick=0;controls['reset']=False
                distance=0.;landing_samples=0;pending_reset_validation=True
                reset_events.append({'cycle':cycle,'tick':tick,'maximum_state_error':error,
                    'reason':reset_reason,'post_step_verified':False})
                reset_events[:]=reset_events[-10:]
                write_json(output/'last_cloth_reload.json',reset_events[-1])
                imageio.imwrite(output/'last_reloaded.png',pixels())
                if controls['paused']:continue
            commanded_speed=0. if cycle_tick*dt<1. else speed
            pose=tread_poses(belt,distance)[order]
            next_pose=tread_poses(belt,distance+commanded_speed*dt)[order]
            velocity=np.zeros((view.count,6),np.float32)
            velocity[:,:3]=(next_pose[:,:3]-pose[:,:3])/dt
            angle=2*np.arctan2(pose[:,4],pose[:,6])
            next_angle=2*np.arctan2(next_pose[:,4],next_pose[:,6])
            velocity[:,4]=((next_angle-angle+np.pi)%(2*np.pi)-np.pi)/dt
            view.set_transforms(torch.as_tensor(pose,device=sim.device),indices)
            view.set_velocities(torch.as_tensor(velocity,device=sim.device),indices)
            distance+=commanded_speed*dt
            apply_target()
            sim.step(render=False)
            for arm in arms:arm.update(dt)
            garment.update(dt)
            sim.render()
            tick+=1
            cycle_tick+=1
            if first_step_reference is None:
                first_step_reference=read_cloth()[:,:3].copy()
            if pending_reset_validation:
                current=read_cloth()
                error=float(np.max(np.linalg.norm(current[:,:3]-state[:,:3],axis=1)))
                reference_error=float(np.max(np.linalg.norm(current[:,:3]-first_step_reference,axis=1)))
                center_error=float(np.linalg.norm(current[:,:3].mean(0)-state[:,:3].mean(0)))
                # Cold-start warmup and gravity already move the cloth during
                # this step. Compare with the original first step, not a frozen
                # zero-step shape, while rejecting the stale right-end state.
                verified=reference_error<.05 and center_error<.05
                reset_events[-1].update(first_step_max_displacement_m=error,
                    first_step_vs_original_max_error_m=reference_error,
                    first_step_center_error_m=center_error,
                    first_step_center_world_m=current[:,:3].mean(0).tolist(),post_step_verified=verified)
                write_json(output/'last_cloth_reload.json',reset_events[-1])
                if not verified:raise RuntimeError('Reloaded cloth did not remain at its initial position after a physical step')
                pending_reset_validation=False
            if video is not None and tick%3==0:video.append_data(pixels())
            if tick%sample_every==0:
                row=record()
                row['tread_velocity_example_m_s']=view.get_velocities()[0].cpu().tolist()
                write_json(output/'transport_status.json',{'status':'running','cycle':cycle,
                    'cycle_time_s':cycle_tick*dt,'belt_speed_m_s':commanded_speed,
                    'auto_reload':controls['auto_reload'],**row})
                if args.live:
                    label.text=f'Running | pass {cycle} | cloth X {row["center_world_m"][0]:+.2f} m'
                landing_samples=landing_samples+1 if row['landing']['landed'] else 0
                if controls['auto_reload'] and landing_samples>=3:
                    imageio.imwrite(output/'last_landed.png',pixels())
                    write_json(output/'last_landing.json',{'cycle':cycle,**row})
                    reset_reason='landed_on_table';controls['reset']=True
            if args.live and tick%90==0:imageio.imwrite(output/'latest_frame.png',pixels())
            if tick>=max_ticks and not first_report_saved:
                save_report(read_cloth());first_report_saved=True
                video.close();video=None
        if not first_report_saved:save_report(read_cloth())
    finally:
        if video is not None:video.close()
        rgb.detach()
    write_json(output/'transport_status.json',{'status':'stopped' if args.live else 'complete',
        'belt_speed_m_s':speed,'tick':tick,'cycle':cycle})
