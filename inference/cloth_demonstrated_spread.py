"""Belt-relative second spread using the median shape of 13 successful dual-spread demonstrations."""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation


# Median change in the two attached material patches at 15 equally spaced phases.
SPAN_MM = [0,.47,2.28,7.65,13.44,19.95,27.73,38.72,51.08,72.07,92.17,116.47,127.44,132.56,137.57]
HEIGHT_MM = [0,0,1.92,6.90,13.10,19.28,25.58,32.63,35.57,32.03,32.08,26.19,17.05,9.93,4.16]


class DemonstratedSpread:
    def __init__(self, servo, state, frame):
        self.servo=servo
        self.start=frame
        self.sides=("Left","Right")
        self.base=[servo.fk(side,state[i:i+6],.007) for side,i in zip(self.sides,(0,7))]
        sep=self.base[1][:2,3]-self.base[0][:2,3]
        span=np.linalg.norm(sep)
        self.direction=sep/max(span,1e-8)
        self.enabled=bool(span>.02 and max(state[6],state[13])<=.020 and all(
            min(servo.guard.kinematic_gaps(side,state[i:i+6],w))>=.012
            for side,i in zip(self.sides,(0,7)) for w in (.007,float(state[i+6]))))
        self.blocked_steps=0

    def target(self, index, frame):
        elapsed=max(0,frame-self.start)
        phase=min(elapsed,len(SPAN_MM)-1)
        pose=self.base[index].copy()
        pose[:2,3]+=np.array([.05*elapsed/30,0])+(.5 if index else -.5)*SPAN_MM[phase]*.001*self.direction
        pose[2,3]+=HEIGHT_MM[phase]*.001
        return pose

    def packet(self,state,frame,stage):
        out=np.tile(np.asarray(state,dtype=float),(50,1))
        current=out[0].copy()
        width_target=.090 if stage=="open" else .007
        for lead in range(12):
            for arm,(side,i) in enumerate(zip(self.sides,(0,7))):
                q=current[i:i+6].copy()
                w=current[i+6]
                goal=self.target(arm,frame+lead+1)
                width=w+np.clip(width_target-w,-.010,.010)
                pose,jac=self.servo.tcp_jacobian(side,q,width)
                orientation=Rotation.from_matrix(goal[:3,:3]@pose[:3,:3].T).as_rotvec()
                matrix=np.vstack((jac[:3],.06*jac[3:],.015*np.eye(6)))
                error=np.r_[goal[:3,3]-pose[:3,3],.06*orientation,np.zeros(6)]
                lower=np.maximum(self.servo.limits[0]-q,-.052)
                upper=np.minimum(self.servo.limits[1]-q,.052)
                if np.any(lower>=upper):
                    self.blocked_steps+=1
                    continue
                step=lsq_linear(matrix,error,bounds=(lower,upper),method="bvls").x
                for scale in (1.,.5,.25,0.):
                    samples=(.25,.5,.75,1.)
                    if all(min(self.servo.guard.kinematic_gaps(side,q+scale*u*step,
                                                               w+u*(width-w)))>=.012 for u in samples):
                        current[i:i+6]=q+scale*step
                        current[i+6]=width
                        break
                else:
                    self.blocked_steps+=1
            out[lead]=current
        out[12:]=current
        return out.astype(np.float32)
