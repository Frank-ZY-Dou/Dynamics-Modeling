"""Forward dynamics of a fixed-base G1 with two articulated WUJI Hand 2.2s.
The only controls are the 69 bounded joint motors. No constraints or targets on props.
"""
from robot import *
def rz(a):return R.from_euler('z',a).as_matrix()
def ry(a):return R.from_euler('y',a).as_matrix()
def rx(a):return R.from_euler('x',a).as_matrix()
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from pathlib import Path
import time
DT=1/1800
A=np.array([.382,0.,.706])
H=.0036
STEP=.035
FOOT=.033
FOAM=np.array([.033,.043,.029])
B=np.array([.15,.002,-.055])
BASE=np.array([.005,-.021,-.016])
motors=69
def physics(count=1,mass=.110,foam=False,slip=1.1,rolling=.002,spin=.007,base=BASE,dt=DT,start=A):
    root=build()
    root.set('model','Contact-driven dish handling')
    root.find('option').attrib.update(timestep=str(dt),integrator='implicitfast',iterations='30',tolerance='1e-9',
        cone='elliptic',solver='Newton',impratio='8',jacobian='sparse')
    w=root.find('worldbody')
    body=w.find('body')
    body.set('pos',fmt(base+[0,0,.793]))
    act=root.find('actuator')
    scales={u.get('joint'):u.get('forcerange') for u in act}
    act.clear()
    for j in body.iter('joint'):
        name=j.get('name')
        if name in scales:
            limits=scales[name]
            if not j.get('armature'):j.set('armature','.0002')
        else:
            t,arm=(88.,.03) if 'waist' in name else ((25.,.008) if 'shoulder' in name or 'elbow' in name else ((25. if 'roll' in name else 5.,.003) if 'wrist' in name else (88.,.025)))
            limits=fmt([-t,t])
            j.set('armature',str(arm))
        ET.SubElement(act,'motor',joint=name,name='drive_'+name,ctrllimited='true',ctrlrange=limits,forcelimited='true',forcerange=limits)
    assert len(act)==motors
    # Disjoint collision groups 1=table 2=dish 4=left hand 8=right hand 16=foam 32=arm.
    def surf(mask,against,mu=.68,tor=.003,rol=.0002,cond=4,st=.0018,priority=0):
        return dict(contype=str(mask),conaffinity=str(against),friction=fmt([mu,tor,rol]),condim=str(cond),
            solref=fmt([st,1.03]),solimp='.89 .97 .0015',priority=str(priority))
    for g in body.iter('geom'):
        key=g.get('mesh','')
        if key.startswith(('l_','r_')):
            left=key.startswith('l_')
            g.set('name',key)
            g.attrib.update(surf(4 if left else 8,(1+2+8) if left else (1+2+4),slip,spin,rolling,6,.002,2))
            digit=next((i for i,k in enumerate(('thumb','index_finger','middle_finger','ring_finger','pinky')) if k in key),None)
            if digit is not None:
                bit=1<<(7+digit+5*int(not left))
                mask=(31<<(7+5*int(not left)))^bit
                g.set('contype',str(int(g.get('contype'))|bit))
                g.set('conaffinity',str(int(g.get('conaffinity'))|mask))
        elif key in ('torso_link','pelvis','head_link'):
            g.set('name',key)
            g.attrib.update(surf(1<<17,4+8+32,.6))
        elif any(name in key for name in ['shoulder_yaw_link','elbow_link','wrist_roll_link','wrist_pitch_link','wrist_yaw_link']):
            g.set('name',key)
            g.attrib.update(surf(32,1+2+16))
    def box(name,x,half):
        ET.SubElement(w,'geom',type='box',name=name,pos=fmt(x),size=fmt(half),**surf(1,2+16,.77))
    box('basin',[.376,.09,.537],[.247,.34,.041])
    box('receiver',[.37,.315,.591],[.242,.142,.015])
    box('divide',[.37,.173,.59],[.243,.012,.036])
    box('front',[.37,-.246,.59],[.243,.012,.036])
    box('rail_L',[.127,.106,.595],[.012,.355,.031])
    box('rail_R',[.609,.106,.642],[.012,.355,.064])
    box('drainer',[.37,.45,.659],[.24,.02,.08])
    # A narrow solid stand exposes the underside. Each new dish has a raised foot.
    top=start[2]-count*STEP+H
    ET.SubElement(w,'geom',type='cylinder',name='pedestal',pos=fmt([*start[:2],(top+.52)/2]),size=fmt([.055,(top-.52)/2]),**surf(1,2,.99,.005,.001,4))
    # The circular rim has no invisible projections. Mesh and pressure points on the foot.
    def cylinder(key,radius,hh,n=48):
        v=[f for z in [-hh,hh] for a in np.arange(n)*2*np.pi/n for f in (radius*np.cos(a),radius*np.sin(a),z)]
        ET.SubElement(root.find('asset'),'mesh',name=key,vertex=fmt(v))
    cylinder('disk',.09,H)
    cylinder('foot',FOOT,.5*(STEP-2*H-.003),24)
    for i in range(count):
        p=ET.SubElement(w,'body',name=f'plate{i}',pos=fmt(start-[0.,0.,i*STEP]+[0,0,(count-i)*.00005]))
        ET.SubElement(p,'freejoint',name=f'free{i}')
        ET.SubElement(p,'inertial',mass=str(mass),pos='0 0 -.0038',diaginertia=fmt(mass*np.array([.00197,.00197,.0037])))
        ET.SubElement(p,'geom',name=f'face{i}',type='mesh',mesh='disk',**surf(2,1+2+4+8+16,.72,.004,.0006,4))
        ET.SubElement(p,'geom',name=f'foot{i}',type='mesh',mesh='foot',pos=fmt([0,0,-STEP*.5+.0015]),**surf(2,1+2+4+8+16))
        for j,x in enumerate(np.arange(8)*np.pi/4):
            ET.SubElement(p,'geom',type='sphere',size='.004',name=f'base{i}_{j}',
               pos=fmt([.029*np.cos(x),.029*np.sin(x),-STEP+H+.004]),**surf(2,1+2+4+8+16,.91,.003,.0004,4))
    if foam:
        sp=ET.SubElement(w,'body',name='sponge',pos='.45 -.055 .82')
        ET.SubElement(sp,'freejoint',name='foam_free')
        ET.SubElement(sp,'inertial',mass='.047',pos='0 0 0',diaginertia=fmt(.047*(FOAM@FOAM-FOAM**2)/3.))
        ET.SubElement(sp,'geom',type='box',size=fmt(FOAM-[0,0,.005]),pos='0 0 .005',name='wash',**surf(16,1+2+4+8+32,.24,.002,.0003,4,.004,1))
        # A compliant contact layer over the scouring face of the foam block.
        pad=surf(16,2,.21,0.,0.,3,.009,1)
        pad['solimp']='.20 .48 .006'
        for ix,x in enumerate(np.linspace(-.026,.026,5)):
            for iy,y in enumerate(np.linspace(-.036,.036,6)):
                ET.SubElement(sp,'geom',type='sphere',size='.007',pos=fmt([x,y,-FOAM[2]+.007]),name=f'scrub_{ix}_{iy}',**pad)
    return root
def compile_model(**kw):
    m=mj.MjModel.from_xml_string(ET.tostring(physics(**kw),encoding='unicode'))
    assert m.neq==m.nmocap==0 and m.nu==motors and np.array_equal(m.actuator_trnid[:,0],np.arange(motors))
    return m
def station(m):
    d=pose(m)
    d.qpos[12:15]=[.21,-.025,.448]
    d.qpos[15:22]=[-.32,.16,-.54,.59,.57,-.66,.44]
    d.qpos[42:49]=[-.17,-.37,.46,.51,.26,-.89,.57]
    d.qpos[22:42]=[.8,-.5,.2,.52]+[.48,.01,.75,.52]*4
    d.qpos[49:69]=[.88,-.51,.35,.56]+[.44,0,.72,.52]*4
    return d
def reach(m,d,s,pos,rot,seed=None,quick=False):
    bid=m.body(s+'_wrist_yaw_link').id
    j=group(m,s)
    lo,hi=m.jnt_range[j].T.copy()
    if s=='left':lo[1]=.105
    else:hi[1]=-.105
    old=d.qpos[j].copy() if seed is None else seed
    def obj(x):
        d.qpos[j]=x
        mj.mj_kinematics(m,d)
        return np.concatenate((d.xpos[bid]-pos,.118*(d.xmat[bid]-rot.ravel()),.003*(x-old)))
    res=least_squares(obj,np.clip(old,lo+.004,hi-.004),bounds=(lo+.004,hi-.004),gtol=1.e-8,max_nfev=14 if quick else 55)
    err=np.linalg.norm(obj(res.x)[:12])*1.e3
    return res.x,err
def gains(m):
    # Joint feedback, not MuJoCo servos on object coordinates.
    kp=np.r_[[750.]*12,[1850.,1850.,2100.],np.tile([930,930,610,670,245,180,180]+[13,13,6,5]+[13,7,6,5]*4,2)]
    kd=np.r_[[11.]*12,[91.,99.,100.],np.tile([29,29,14,15,3.8,2.8,2.8]+[.15,.15,.067,.056]+[.162,.073,.067,.056]*4,2)]
    return kp,kd
