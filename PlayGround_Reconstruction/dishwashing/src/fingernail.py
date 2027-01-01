"""Rigid, unpowered stainless pick on the distal thumb. This geometry also renders with the hand."""
import numpy as np
import mujoco as mj
from contact_model import station,ET,fmt,wpose
from contact_servo import left_grip
from types import SimpleNamespace
Z=np.array([0.,0.,1.])
def basis(m,d,g,r):
    w,T=wpose(d,'left')
    tip=d.body('l_thumb_tip_sensor_frame')
    U=np.stack([g.direction,np.cross(Z,g.direction),Z])
    W=U@g.T@T.T
    o=W@(tip.xpos-w)+U@(-g.offset+r*g.direction)
    return o,W@tip.xmat.reshape(3,3)
def attach(root,q,grip,r,h,toe=.074,thick=.00135,half=.0095):
    model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    d=station(model)
    g=left_grip(model,d,yaw=-.12,source=grip)
    g.q[:4]=q
    d.qpos[22:42]=g.q
    mj.mj_forward(model,d)
    o,T=basis(model,d,g,r)
    # x increases into the rim. Cap the very end to keep corners out of the ceramic.
    u=o+T@np.r_[0.,0.,-.020]
    high=-h+.00020
    mesh=root.find('asset')
    device=ET.SubElement(root.find(".//body[@name='l_thumb_tip_sensor_frame']"),'body',name='l_thumb_clip')
    def block(name,pts,density):
        verts=np.array(pts)
        v=(verts-o)@T
        ET.SubElement(mesh,'mesh',name=name,vertex=fmt(v.ravel()))
        ET.SubElement(device,'geom',type='mesh',mesh=name,name=name,contype='132',conaffinity=str(1+2+8+16+128*30),
            group='2',density=str(density),condim='6',priority='2',friction='1.1 .006 .0012',
            solref='.00135 1.0',solimp='.94 .998 .0005')
    base=min(u[0],-.103)
    block('l_thumb_nail',[(x,y,z) for x,span,dz in [(base-.003,half,0.),(-toe-.002,half,0.),(-toe,half-.0015,.00026)]
                         for y in (-span,span) for z in (high-thick+dz,high-dz)],7700)
    block('l_thumb_mount',[(x+dx,y+dy,z) for x,y,z in [(base+.001,0.,high-.0006),(u[0],u[1],min(u[2],high-.005))]
                          for dx in (-.003,.003) for dy in (-.006,.006)],1340)
def fingers(m,d,g,q,r,h,close):
    g.q[:4]=q
    f,op,wide=close(m,d,g)
    o,T=basis(m,d,g,r)
    b=d.body('l_thumb_tip_sensor_frame')
    p=b.xpos+b.xmat.reshape(3,3)@T.T@(np.r_[-.082,0.,-h]-o)
    J=np.zeros((3,m.nv))
    mj.mj_jac(m,d,J,None,p,b.id)
    w,M=wpose(d,'left')
    W=g.T@M.T@J[:,22:26]
    f[:4]=W[2]
    inv=W.T@np.linalg.inv(W@W.T+np.eye(3)*.000022)
    op[:4]=inv@(-.0021*Z)
    wide[:4]=inv@(-.0035*Z-.008*g.direction)
    return f,op,wide
