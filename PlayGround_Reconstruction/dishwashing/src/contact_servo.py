"""Plan joint references and roll out motor torques with MuJoCo."""
from contact_model import *
from types import SimpleNamespace
from scipy.interpolate import CubicSpline,PchipInterpolator
Z=np.array([0.,0.,1.])
def left_grip(m,d,*,yaw=-.12,source):
    Y=rz(yaw)
    anchor=Y@np.array(source['anchor'])*.001
    T=Y@R.from_euler('xy',source['rp']).as_matrix()
    finger=np.r_[source['q'],.30,.23,.61,.41,.31,.19,.6,.38]
    direction=Y@rz(source['a'])[:,0]
    return SimpleNamespace(q=finger,T=T,offset=anchor,direction=direction,solution=source)
def close(m,d,g):
    d.qpos[22:42]=g.q
    mj.mj_fwdPosition(m,d)
    w,M=wpose(d,'left')
    J=np.zeros((3,m.nv))
    push=np.zeros(20);op=np.zeros(20);wide=np.zeros(20)
    for i,z in enumerate(['thumb','index_finger','middle_finger']):
        b=d.body('l_'+z+'_tip_sensor_frame')
        p=b.xpos+b.xmat.reshape(3,3)@np.array([0,0,-.020 if i==0 else -.018])
        mj.mj_jac(m,d,J,None,p,b.id)
        W=g.T@M.T@J[:,22+4*i:26+4*i]
        s=slice(i*4,i*4+4)
        push[s]=W[2]*(1 if i==0 else -.5)
        Jplus=W.T@np.linalg.inv(W@W.T+np.eye(3)*.000022)
        op[s]=Jplus@(Z*(-.0031 if i==0 else .006))
        wide[s]=Jplus@(Z*(-.004 if i==0 else .015)-g.direction*(.033 if i==0 else .0))
    return push,op,wide
def hand_angles(q,m):
    return np.clip(q,m.jnt_range[22:42,0]+.005,m.jnt_range[22:42,1]-.005)
def prepare(m,q,ff,err=None):
    vel=np.gradient(q,m.opt.timestep,axis=0)
    acc=np.zeros((len(q),m.nv));acc[:,:69]=np.gradient(vel,m.opt.timestep,axis=0)
    return SimpleNamespace(q=q,v=vel,acc=acc,ff=ff,err=err)
def foam_grip(m,d,*,force=5.,foamdata):
    anchor=np.asarray(foamdata['anchor'])*.001
    fingers=np.asarray(foamdata['q'])
    d.qpos[49:69]=fingers
    mj.mj_fwdPosition(m,d)
    w,T=wpose(d,'right')
    J=np.zeros((3,m.nv))
    grip=np.zeros(20)
    for i,z in enumerate(['thumb','index_finger','middle_finger','ring_finger','pinky']):
        b=d.body('r_'+z+'_tip_sensor_frame')
        p=b.xpos+b.xmat.reshape(3,3)@np.array([0,0,-.020 if i==0 else -.018])
        mj.mj_jac(m,d,J,None,p,b.id)
        grip+=(T[:,0]@J[:,49:69])*[1,-.317,-.254,-.231,-.198][i]*force
    return anchor,fingers,grip
