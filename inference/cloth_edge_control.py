"""RGB belt-plane cloth edges and feedback-controlled second spread."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class Edges:
    """D435i calibration from the evaluation scene's fixed camera and conveyor."""
    def __init__(self):
        self.grids = {}
        self.eye = np.array([0,.8,1.48])
        self.forward = np.array([0.,-.50,-.46])
        self.forward /= np.linalg.norm(self.forward)
        self.right = np.array([-1.,0.,0.])
        self.up = np.cross(self.right,self.forward)

    def detect(self,rgb,*,with_area=False, depth=None, gripper_boxes=()):
        self.depth_samples = [None, None]
        small=cv2.resize(rgb,(320,240),interpolation=cv2.INTER_AREA)
        if not self.grids:
            v,u=np.indices(small.shape[:2])
            rays=(self.forward + ((u-159.5)*np.tan(np.deg2rad(69/2))/160)[:,:,None]*self.right
                  - ((v-119.5)*np.tan(np.deg2rad(54.5387/2))/120)[:,:,None]*self.up)
            plane=self.eye + rays*((1.028-self.eye[2])/rays[:,:,2])[:,:,None]
            self.grids["xy"]=plane[:,:,:2]
        xy=self.grids["xy"]
        r,g,b=small.astype(float).transpose(2,0,1)
        # Mask the green conveyor and dark robot fingers, use the largest remaining
        # fabric-sized component on the interior of the belt.
        mask=(abs(xy[:,:,0])<.42)&(abs(xy[:,:,1]-.37)<.176)
        mask &= (np.maximum(r,b)>.94*g) & (np.maximum(r,b)>56)
        clean=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        n,labels,stats,_=cv2.connectedComponentsWithStats(clean)
        for i in sorted(range(1,n),key=lambda i:stats[i,cv2.CC_STAT_AREA],reverse=True):
            pts=xy[labels==i]
            if len(pts)<100:
                break
            if np.ptp(pts[:,0])<.045 or np.ptp(pts[:,1])<.024:
                continue
            ends=[]
            for lo,hi in ((.07,.20),(.80,.93)):
                x1,x2=np.quantile(pts[:,0],[lo,hi])
                strip=pts[(pts[:,0]>=x1)&(pts[:,0]<=x2)]
                mid=np.median(strip,axis=0)
                ends.append(strip[np.argmin(np.linalg.norm(strip-mid,axis=1))])
            if depth is not None:
                from cloth_edge_depth import correct_edges
                ends, self.depth_samples = correct_edges(np.array(ends),xy,labels,i,depth,self.eye,self.forward,1.028,1.02,gripper_boxes)
            if with_area:
                if "cell_area" not in self.grids:
                    # Absolute world-plane area represented by each pixel near the belt.
                    dr,dc=np.gradient(xy,axis=(0,1))
                    self.grids["cell_area"]=np.abs(dc[:,:,0]*dr[:,:,1]-dc[:,:,1]*dr[:,:,0])
                return np.array(ends),float(self.grids["cell_area"][labels==i].sum())
            return np.array(ends)
        return (None,None) if with_area else None


class ClothEdgeServo:
    def __init__(self,guard,calibration,*,bounded_transit=False,spread_lift_mm=60.,hover_ramp_frames=8,planned_hover=False,belt_follow_lay=False,immediate_transition=False, use_edge_depth=False, cross_sweep_mm=0., demonstrated_spread=False):
        self.bounded_transit=bounded_transit
        if not 14 <= spread_lift_mm <= 60:
            raise ValueError("spread lift must be between lay height (14 mm) and 60 mm")
        self.spread_lift_m=spread_lift_mm/1000.
        if not 3 <= hover_ramp_frames <= 8:
            raise ValueError("bounded hover ramp must be 3 to 8 frames")
        self.hover_ramp_frames=hover_ramp_frames
        self.planned_hover=planned_hover
        self.belt_follow_lay=belt_follow_lay
        self.immediate_transition=immediate_transition
        self.lay_start=None
        self.lay_anchors=None
        if planned_hover:
            from soft_measured_clearance import MeshBounds
            self.hover_bounds=MeshBounds(guard)
        self.hover_feedback=None
        self.guard=guard
        spec=json.loads(Path(calibration).read_text())
        self.widths=np.asarray(spec["width_m"])
        self.offset=np.asarray(spec["tcp_offset_m"])
        self.limits=np.asarray(spec["joint_limits_rad"]).T
        self.camera=Edges()
        self.depth_envelope=None
        self.depth_feedback=None
        if use_edge_depth:
            from soft_retry_geometry import GripperEnvelope
            self.depth_envelope=GripperEnvelope(guard)
        if not np.isfinite(cross_sweep_mm) or not 0 <= cross_sweep_mm <= 100:
            raise ValueError("Cross-belt sweep must be between 0 and 100 mm")
        self.cross_sweep_m = cross_sweep_mm / 1000.
        self.demonstrated_spread=demonstrated_spread
        self.spread_profile=None
        self.cross_start = None
        self.cross_shift = 0.
        self.stage="hover"
        self.started=None
        self.edges=None
        self.edge_frame=None
        self.targets=None
        self.grasp_poses=None
        self.log=[]

    def fk(self,side,q,w):
        guard=self.guard
        T=guard.bases[side].copy()
        for i,a in enumerate(q):
            T=T@guard.arm_fp[i]@guard._rot4(guard.arm_axes[i],a)@guard.arm_ifc[i]
        T=T@guard.mount
        tip=np.array([np.interp(w,self.widths,col) for col in self.offset.T])
        T[:3,3]+=T[:3,:3]@tip
        return T

    def _ik(self,side,q,w,goal):
        rot=goal[:3,:3].T
        def error(angles):
            pose=self.fk(side,angles,w)
            delta=Rotation.from_matrix(rot@pose[:3,:3]).as_rotvec()
            return np.r_[pose[:3,3]-goal[:3,3],.10*delta]
        result=least_squares(error,np.clip(q,*self.limits),bounds=self.limits,max_nfev=16)
        return result.x if np.linalg.norm(error(result.x)[:3])<.012 else q

    def tcp_jacobian(self, side, q, width):
        guard=self.guard
        transform=guard.bases[side].copy()
        axes,origins=[],[]
        for i,angle in enumerate(q):
            joint=transform@guard.arm_fp[i]
            origins.append(joint[:3,3])
            axes.append(joint[:3,:3]@guard.arm_axes[i])
            transform=joint@guard._rot4(guard.arm_axes[i],angle)@guard.arm_ifc[i]
        pose=transform@guard.mount
        tip=np.array([np.interp(width,self.widths,col) for col in self.offset.T])
        pose[:3,3]+=pose[:3,:3]@tip
        linear=np.cross(axes,pose[:3,3]-np.array(origins)).T
        return pose,np.vstack((linear,np.array(axes).T))

    def plan_hover(self, st, goals, errors):
        from ur3_fk_guard import command_width_to_angle
        out=np.repeat(st[None,:],50,axis=0)
        completed=[]
        for i,(side,sl,wi) in enumerate((("Left",slice(0,6),6),("Right",slice(7,13),13))):
            q=st[sl].astype(float)
            w=float(st[wi])
            orientation=self.fk(side,q,w)[:3,:3]
            count=0
            for start in range(0,21,3):
                tcp,jac=self.tcp_jacobian(side,q,w)
                goal=goals[i].copy()
                # The target already includes three frames of conveyor lead.
                goal[0]+=.05*start/30
                move=goal-tcp[:3,3]
                if np.linalg.norm(move[:2])>.035:
                    move[2]=max(0.,move[2])
                move*=min(1.,.035/max(1.e-8,np.linalg.norm(move)))
                angular=Rotation.from_matrix(orientation@tcp[:3,:3].T).as_rotvec()
                jac[3:]*=.10
                step=jac.T@np.linalg.solve(jac@jac.T+.025**2*np.eye(6),np.r_[move,.10*angular])
                step*=min(1.,.12/max(1.e-8,np.abs(step).max()))
                dest=np.clip(q+step,*self.limits)
                if np.abs(dest-q).max()>.120001:
                    break
                dest_w=w+np.clip(.090-w,-.030,.030)
                samples=q+np.arange(1,10)[:,None]*(dest-q)/9
                widths=w+np.arange(1,10)*(dest_w-w)/9
                angles=[command_width_to_angle(width) for width in widths]
                certified=self.hover_bounds.all_clear(side,np.column_stack((samples,angles)),.014)
                for k,(candidate,next_w) in enumerate(zip(samples,widths),1):
                    if not certified and min(self.guard.kinematic_gaps(side,candidate,next_w))<.014:
                        break
                    if k%3==0:
                        out[count,sl]=candidate
                        out[count,wi]=next_w
                        count+=1
                if count!=start+3:
                    break
                q,w=dest,dest_w
            if count:
                out[count:,sl]=out[count-1,sl]
                out[count:,wi]=out[count-1,wi]
            completed.append(count)
        self.hover_feedback=dict(error_mm=(1000*np.array(errors)).tolist(),planned_frames=completed,target_xy=self.targets.tolist())
        return out.astype(np.float32)

    def supported_lay_xy(self, arm, frame):
        # Keep the midpoint moving with the belt while easing the two grasp points apart.
        age=max(0,frame-self.lay_start)
        fraction=min(1.,age/12.)
        fraction=fraction*fraction*(3.-2.*fraction)
        separation=self.lay_anchors[1]-self.lay_anchors[0]
        extra=separation*min(.20,.050/max(1e-8,np.linalg.norm(separation)))
        return self.lay_anchors[arm]+np.array([.05*age/30.,0.])+(.5 if arm else -.5)*fraction*extra

    def enter(self,stage,frame):
        self.stage=stage
        self.started=frame
        self.log.append(dict(stage=stage,frame=frame))

    def action(self,st,frame,rgb,samples,*,reuse_targets=False,depth=None):
        self.hover_feedback=None
        if not reuse_targets:
            self.depth_feedback=None
        if self.started is None:
            self.enter("hover",frame)
            self.grasp_poses=[]
            for side,sl,widx in (("Left",slice(0,6),6),("Right",slice(7,13),13)):
                sample=samples[side]
                self.grasp_poses.append(self.fk(side,sample[sl],sample[widx]))
        planning_stage=self.stage
        age=frame-self.started
        if self.stage in ("hover","pinch") and not reuse_targets:
            if self.depth_envelope is None:
                obs=self.camera.detect(rgb)
            else:
                from ur3_fk_guard import command_width_to_angle
                states=[]
                for j in (0,7):
                    angle=command_width_to_angle(float(st[j+6]))
                    states.append(np.r_[st[j:j+6], angle, -angle, -angle, angle])
                obs=self.camera.detect(rgb,depth=depth,gripper_boxes=self.depth_envelope.boxes(states))
                self.depth_feedback=dict(received=depth is not None, picks=self.camera.depth_samples)
            if obs is not None:
                # Suppress abrupt contour jumps when a jaw occludes the garment.
                if self.edges is None:
                    self.edges=obs
                else:
                    expected=self.edges + [(frame-self.edge_frame)*.05/30,0]
                    self.edges=expected+np.clip(obs-expected,-.024,.024)
                self.edge_frame=frame
            if self.edges is None:
                if age>=15: self.enter("finish",frame)
                return np.repeat(st[None,:],50,axis=0)
            target_xy=self.edges.copy()
            target_xy[:,0] += (.05/30)*(min(frame-self.edge_frame,9)+3)
            self.targets=target_xy
        if self.stage=="finish":
            return np.repeat(st[None,:],50,axis=0)
        target=st.copy()
        errors=[]
        hover_goals=[]
        pose_goals=[]
        supported_lay=self.belt_follow_lay and self.stage in ("spread","lay","open")
        if supported_lay and self.lay_start is None:
            self.lay_start=frame
            self.lay_anchors=np.array([self.fk(side,st[sl],st[wi])[:2,3] for side,sl,wi in
                (("Left",slice(0,6),6),("Right",slice(7,13),13))])
            if self.demonstrated_spread and self.stage=="spread":
                from cloth_demonstrated_spread import DemonstratedSpread
                self.spread_profile=DemonstratedSpread(self,st,frame)
                self.log.append(dict(stage="demo_spread_start" if self.spread_profile.enabled else "demo_spread_skip",frame=frame))
        use_profile=supported_lay and self.spread_profile is not None and self.spread_profile.enabled
        if (self.cross_sweep_m and self.cross_start is None and self.stage=="spread"
                and max(st[6],st[13]) < .035):
            # Both palms receive the same Y translation. Cap it by the room available to both.
            if supported_lay:
                # Supported lay can widen the span for 12 frames. Reserve room for
                # the full path of both actual grips before translating either grip.
                last = self.lay_start + 12
                end_y = [self.supported_lay_xy(arm,last)[1] for arm in (0,1)]
                y = np.clip(np.r_[self.lay_anchors[:,1],end_y],.25,.49)
            else:
                y = np.clip(self.targets[:,1],.25,.49)
            lower_room, upper_room = y.min()-.25, .49-y.max()
            self.cross_shift = (min(self.cross_sweep_m,upper_room) if upper_room>lower_room
                                else -min(self.cross_sweep_m,lower_room))
            self.cross_start = frame
        sweep = 0.
        if self.cross_start is not None and self.stage in ("spread","lay","open"):
            u = np.clip((frame-self.cross_start)/15.,0.,1.)
            sweep = self.cross_shift * u*u*(3.-2.*u)
        for i,(side,sl,widx) in enumerate((("Left",slice(0,6),6),("Right",slice(7,13),13))):
            q=st[sl]
            pose=self.grasp_poses[i].copy()
            pose[:2,3]=self.targets[i]
            z_grab=float(np.clip(pose[2,3],1.036,1.057))
            width=.090 if self.stage in ("hover","pinch","open") else .007
            pose[2,3]=z_grab + {"hover":.040,"pinch":0,"close":0,"spread":self.spread_lift_m,"lay":.014,"open":.015}[self.stage]
            if supported_lay:
                pose[:2,3]=self.supported_lay_xy(i,frame)
                pose[1,3]=np.clip(pose[1,3],.25,.49) + sweep
                pose[2,3]=z_grab+(.015 if self.stage=="open" else .014)
            elif self.stage in ("spread","lay","open"):
                pose[0,3]+=(-1 if i==0 else 1)*.055
                pose[1,3]=np.clip(pose[1,3],.25,.49) + sweep
            if use_profile:
                pose=self.spread_profile.target(i,frame)
            errors.append(np.linalg.norm(self.fk(side,q,st[widx])[:3,3]-pose[:3,3]))
            if self.planned_hover and self.stage=="hover":
                hover_goals.append(pose[:3,3].copy())
                continue
            if self.bounded_transit and self.stage=="hover":
                current=self.fk(side,q,st[widx])
                delta=pose[:3,3]-current[:3,3]
                if np.linalg.norm(delta[:2]) > .035:
                    delta[2]=max(0.,delta[2])
                pose[:3,3]=current[:3,3]+delta*min(1.,.035/max(1e-8,np.linalg.norm(delta)))
                pose[:3,:3]=current[:3,:3]
            pose_goals.append((side,sl,widx,width,pose))
        durations={"hover":(4,20),"pinch":(3,13),"close":(7,14),"spread":(9,20),"lay":(6,15),"open":(5,12)}
        low,high=durations[self.stage]
        if self.belt_follow_lay and self.stage=="spread":
            low=14 if use_profile else 12
        reached=max(errors)<.019
        if self.stage=="close":
            reached=max(st[6],st[13])<.035
        if self.stage=="open":
            reached=min(st[6],st[13])>.055
        if (reached and age>=low) or age>=high:
            if self.belt_follow_lay and self.stage=="close" and not reached:
                self.enter("finish",frame)
            elif self.stage in ("hover","pinch") and max(errors)>.065:
                self.enter("finish",frame)
            else:
                stages=list(durations)+["finish"]
                self.enter(stages[stages.index(self.stage)+1],frame)
        if self.immediate_transition and self.stage!=planning_stage:
            # Entry uses the verified observation and the already-filtered targets.
            # All phase dwell minima are positive, so only one transition can occur here.
            return self.action(st,frame,rgb,samples,reuse_targets=True)
        if use_profile:
            return self.spread_profile.packet(st,frame,planning_stage)
        for side,sl,widx,width,pose in pose_goals:
            target[sl]=self._ik(side,st[sl],width,pose)
            target[widx]=width
        # Per-waypoint speed bound for smooth adoption after measured observation age.
        if self.planned_hover and planning_stage=="hover":
            return self.plan_hover(st,hover_goals,errors)
        delta=target-st
        frames=np.arange(1,51)[:,None]
        limits=np.array([.052]*6+[.010]+[.052]*6+[.010])
        if self.bounded_transit and planning_stage=="hover":
            out=np.repeat(st[None,:],50,axis=0)
            accepted_fractions=[]
            for side,sl,wi in (("Left",slice(0,6),6),("Right",slice(7,13),13)):
                scale=min(1.,.12/max(1e-8,np.max(abs(delta[sl]))))
                dq=delta[sl]*scale
                dw=np.clip(delta[wi],-.030,.030)
                allowed=0.
                for fraction in (.25,.50,.75,1.):
                    gaps=self.guard.kinematic_gaps(side,st[sl]+fraction*dq,st[wi]+fraction*dw)
                    if min(gaps)<.014:
                        break
                    allowed=fraction
                accepted_fractions.append(allowed)
                ramp=np.minimum(frames/self.hover_ramp_frames,allowed)
                out[:,sl]+=ramp*dq
                out[:,wi]+=ramp[:,0]*dw
            if self.hover_ramp_frames != 8:
                self.hover_feedback=dict(error_mm=(1000*np.array(errors)).tolist(),safe_fractions=accepted_fractions,
                                         target_xy=self.targets.tolist())
            return out.astype(np.float32)
        return (st+np.clip(delta,-frames*limits,frames*limits)).astype(np.float32)
