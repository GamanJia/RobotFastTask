"""Batch the unmodified nominal-waypoint geometry while preserving sequential FK lift decisions."""
import numpy as np
from soft_measured_clearance import MeshBounds
from ur3_fk_guard import UR3FKClearanceGuard

class BatchedChunkGuard(UR3FKClearanceGuard):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.bounds=MeshBounds(self)
        self.nominal={}
        self.vertices=[np.ascontiguousarray(v.T) for _,v,_ in self.meshes]

    def kinematic_gaps(self,side,q6,width_m):
        key=(side,np.asarray(q6,dtype=np.float64).tobytes(),float(width_m))
        gaps=self.nominal.get(key)
        return gaps if gaps is not None else super().kinematic_gaps(side,q6,width_m)

    def nominal_gaps(self,side,joints):
        poses=self.bounds.link_transforms(side,joints)
        result=np.full((len(joints),2),np.inf)
        for i,(_,_,gripper) in enumerate(self.meshes):
            transform=poses[:,i]
            xyz=transform[:,:3,:3]@self.vertices[i]+transform[:,:3,3,None]
            x,y,z=xyz[:,0],xyz[:,1],xyz[:,2]
            over=(x.min(1)<=self.x1)&(x.max(1)>=self.x0)&(y.min(1)<=self.y1)&(y.max(1)>=self.y0)
            col=0 if gripper else 1
            result[over,col]=np.minimum(result[over,col],z.min(1)[over]-self.belt_top)
        return result

    def guard_action_chunk(self,actions,**kwargs):
        n=min(len(actions),int(kwargs.get("check_steps",28)))
        try:
            for side,offset in (("Left",0),("Right",7)):
                arm=np.asarray(actions[:n,offset:offset+6],dtype=np.float32).astype(np.float64)
                widths=np.asarray(actions[:n,offset+6],dtype=np.float32).astype(np.float64)
                if not len(arm):continue
                low=np.zeros(n);high=np.full(n,1.04);w=np.clip(widths,0,.145)
                for _ in range(24):
                    mid=(low+high)*.5
                    wider=(.145-2*(.064*(1-np.cos(mid))+.0582*np.sin(mid)))>w
                    low=np.where(wider,mid,low);high=np.where(wider,high,mid)
                a=(low+high)*.5
                joints=np.column_stack((arm,a,-a,-a,a))
                for q,width,gaps in zip(arm,widths,self.nominal_gaps(side,joints),strict=True):
                    self.nominal[(side,q.tobytes(),float(width))]=tuple(gaps)
            return super().guard_action_chunk(actions,**kwargs)
        finally:
            self.nominal.clear()
