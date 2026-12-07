"""Offset the first short-sleeve left pick horizontally at fixed wrist rotation before FK safety checks."""
import numpy as np


class FirstPickOffset:
    def __init__(self, guard, xy_mm):
        self.guard=guard
        self.xy=np.asarray(xy_mm,dtype=float)/1000
        if self.xy.shape!=(2,) or not np.isfinite(self.xy).all() or np.linalg.norm(self.xy)>.012:
            raise ValueError("First-pick offset must be a finite planar vector within 12 mm")
        self.first_close=None
        self.eye=np.eye(6)
        self.joint_limits=np.pi*np.array([2,2,1,2,2,2])

    def pose_jacobian(self,q):
        n=len(q)
        guard=self.guard
        bounds=guard.bounds
        relatives=(bounds.constant[:6]+bounds.cosine[:6]*np.cos(q)[:,:,None,None]
                   +bounds.sine[:6]*np.sin(q)[:,:,None,None])
        current=np.broadcast_to(guard.bases["Left"],(n,4,4))
        origins=[];axes=[]
        for i in range(6):
            axis_pose=current@guard.arm_fp[i]
            origins.append(axis_pose[:,:3,3]);axes.append(axis_pose[:,:3,:3]@guard.arm_axes[i])
            current=current@relatives[:,i]
        axes=np.stack(axes,axis=1);r=current[:,None,:3,3]-np.stack(origins,axis=1)
        return current,np.concatenate([np.cross(axes,r),axes],axis=2).transpose(0,2,1)

    def apply(self,frame,actions,measured_width):
        if frame>100:return actions,0
        if measured_width<.035 and self.first_close is None:self.first_close=frame
        closed=np.flatnonzero(actions[:,6]<.035)
        if self.first_close is None and not len(closed):return actions,0
        target=self.first_close if self.first_close is not None else frame+int(closed[0])
        age=frame+np.arange(len(actions))-target
        gain=np.minimum(np.clip((age+14)/10,0,1),np.clip((15-age)/8,0,1))
        gain=gain*gain*(3-2*gain)
        inds=np.flatnonzero(gain>0)
        if not len(inds):return actions,0
        orig=actions[inds,:6].astype(np.float64)
        q=orig.copy()
        pose,_=self.pose_jacobian(q)
        desired=pose[:,:3,3].copy()
        desired[:,:2]+=gain[inds,None]*self.xy
        for _ in range(2):
            now,J=self.pose_jacobian(q)
            Rdiff=pose[:,:3,:3]@now[:,:3,:3].transpose(0,2,1)
            omega=.5*np.column_stack([Rdiff[:,2,1]-Rdiff[:,1,2],Rdiff[:,0,2]-Rdiff[:,2,0],Rdiff[:,1,0]-Rdiff[:,0,1]])
            err=np.column_stack([desired-now[:,:3,3],omega])
            jt=J.transpose(0,2,1)
            dq=(jt@np.linalg.solve(J@jt+1e-5*self.eye,err[...,None]))[:,:,0]
            q+=np.clip(dq,-.09,.09)
        final,_=self.pose_jacobian(q)
        ok=(np.linalg.norm(final[:,:3,3]-desired,axis=1)<.0006)&(np.max(abs(q-orig),axis=1)<.16)
        ok&=np.linalg.norm(final[:,:3,:3]-pose[:,:3,:3],axis=(1,2))<.003
        ok&=np.all(abs(q)<=self.joint_limits,axis=1)
        if not np.any(ok):return actions,0
        result=actions.copy();result[inds[ok],:6]=q[ok]
        return result,int(ok.sum())
