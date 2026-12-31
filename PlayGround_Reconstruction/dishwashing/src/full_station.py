"""A single free stack on the solid bottom of the wash basin. Only the 69 robot joints have motors."""
from contact_servo import *
from contact_model import physics
from dataclasses import dataclass,asdict,replace
import math, copy
def pack(x):return json.dumps(x,indent=1,default=lambda a:a.tolist())
def recipe_data():
    return json.loads((Path(__file__).parent/'full_fingers.json').read_text())
DISHES=19
RESERVE=7
COUNT_PLATES=DISHES+RESERVE
TOPZ=.725
PITCH=.00765
H=.00195
CLIP=[1.1209080237,-1.0990872994,.4110151872,1.0862257409]
NAIL_CENTER=-.004
AT=np.array([.374,-.008,TOPZ])
G1BASE=np.array([-.045,-.024,-.132])
MASS=.110
FOOT_R=.062
RAD=.09
PADX=.039
PADY=.0675
PAD_OFFSET_Y=-.0085
PADZ=.034
PADR=.014
PADS=np.array([[x,y,-PADZ+PADR] for x in np.linspace(-PADX+PADR, PADX-PADR,7) for y in np.linspace(-.076+PADR,.059-PADR,12)])
LEDGE=float(os.environ.get('HB_LEDGE_Z','.585'))
FRONT_LEFT=float(os.environ.get('HB_LEFT_STACK','.09'))
TUB=float(os.environ.get('HB_REAR_Z','0.537'))
def station_model(count=COUNT_PLATES,mu=1.12,ball=.002,step=DT,*,pitch=PITCH,top=TOPZ,stack_mu=1.18,origin=G1BASE):
    root=physics(count=count,base=origin,start=AT,foam=True,slip=mu,dt=step)
    w=root.find('worldbody')
    a=root.find('asset')
    option=root.find('option')
    option.attrib.update(iterations='28',tolerance='1e-9',impratio='50')
    def box(key,xyz,h):
        ET.SubElement(w,'geom',type='box',pos=fmt(xyz),size=fmt(h),name=key,
           contype='1',conaffinity='18',condim='3',friction='.74 .002 .0003',
           solref='.0021 1.08',solimp='.91 .98 .001')
    for g in list(w.findall('geom')):w.remove(g)
    floor=top-count*pitch+H
    box('sink_floor',[.37,-.036,floor-.018],[.231,.201,.018])
    w.find("geom[@name='sink_floor']").attrib.update(friction='1.24 .002 .0002',solref='.0015 1.0',solimp='.965 .998 .0004')
    box('rear_floor',[.37,.304,TUB-.015],[.241,.143,.015])
    w.find("geom[@name='rear_floor']").attrib.update(solref='.0048 1.3',friction='1.05 .002 .0003')
    box('divide',[.37,.173,.573],[.243,.009,.066])
    box('front',[.37,-.246,.59],[.243,.012,.036])
    box('rail_L',[.127,.106,.539],[.012,.355,.046])
    if LEDGE>.5851:
        box('rear_ledge',[.127,.323,(LEDGE+.585)/2],[.012,.135,(LEDGE-.585)/2])
    box('rail_R',[.609,.106,.622],[.012,.355,.116])
    box('drainer',[.37,.465,.650],[.244,.014,.145])
    box('rear_front_low',[.37,.173,.384],[.243,.009,.126])
    box('rear_L_low',[.127,.307,.384],[.012,.163,.126])
    box('rear_R_low',[.609,.307,.384],[.012,.163,.126])
    box('back_low',[.37,.465,.391],[.244,.014,.136])
    for name,x,y in [('extra0',.25,-.150),('extra1',.496,-.150)]:
        h=.045 if name=='extra1' else FRONT_LEFT*.5
        ET.SubElement(w,'geom',name=name,type='cylinder',pos=fmt([x,y,floor+h]),size=fmt([.083,h]),contype='1',conaffinity='62',condim='3')
    for j,(p,q,r) in enumerate([([.486,.105,.968],[.486,.105,1.036],.0113),
       ([.482,.105,1.036],[.61,.033,1.05],.016),([.581,-.073,.894],[.581,.16,.894],.018),
       ([.552,-.073,.894],[.552,-.073,.946],.012),([.552,.16,.894],[.552,.16,.946],.012)]):
        ET.SubElement(w,'geom',name=f'mixer{j}',type='capsule',fromto=fmt(p+q),size=str(r),contype='1',conaffinity='62',condim='3')
    # Shallow dishes with a circular foot and four small load patches.
    a.find("mesh[@name='disk']").set('vertex',fmt([v for z in [-H,H] for t in np.arange(48)*2*np.pi/48
                                     for v in (RAD*np.cos(t),RAD*np.sin(t),z)]))
    gap=pitch-2*H
    assert gap>.001
    hh=(gap-.00085)/2
    a.find("mesh[@name='foot']").set('vertex',fmt([v for z in [-hh,hh] for t in np.arange(24)*2*np.pi/24
                                     for v in (FOOT_R*np.cos(t),FOOT_R*np.sin(t),z)]))
    for i in range(count):
        body=w.find(f"body[@name='plate{i}']")
        body.set('pos',fmt([*AT[:2],top-i*pitch]))
        body.find('inertial').attrib.update(pos=fmt([0,0,-min(.005,gap*.23)]),diaginertia=fmt(MASS*np.array([.00198,.00198,.00371])))
        for g in list(body.findall('geom')):
            name=g.get('name')
            g.attrib.update(condim='3',friction=fmt([stack_mu,.002,.0001]),solref='.00135 1.0',solimp='.966 .998 .0004')
            if name.startswith('foot'):g.set('pos',fmt([0,0,-pitch/2+.000425]))
            if name.startswith('base'):
                j=int(name.split('_')[1])
                if j>=4:body.remove(g);continue
                t=j*np.pi/2+.32
                g.set('size',str(ball));g.set('pos',fmt([(FOOT_R-ball)*np.cos(t),(FOOT_R-ball)*np.sin(t),-pitch+H+ball]))
    sp=w.find("body[@name='sponge']")
    for g in list(sp.findall('geom')):
        if g.get('name')=='wash':
            g.attrib.update(size='.033 .043 .024',pos='0 0 .005',priority='3',friction='1.75 .009 .003',condim='6',solref='.00155 1.0',solimp='.94 .986 .001')
        else:sp.remove(g)
    # Raised ribs at the thumb and between the fingertips on the opposite side.
    for i,(x,k) in enumerate([(-.038,-.012),(-.038,.019),(.038,-.0235),(.038,.0),(.038,.0235),(.038,.047)]):
        ET.SubElement(sp,'geom',type='box',pos=fmt([x,k,.005]),size='.0055 .002 .015',
            name=f'rib{i}',contype='16',conaffinity='47',friction='1.45 .004 .001',
            condim='4',solref='.002 1.',solimp='.81 .98 .001',priority='3')
    # A compliant, flared scouring face. Patches respond through normal and tangential forces.
    face_grid=PADS
    for i,c in enumerate(face_grid):
        ET.SubElement(sp,'geom',type='sphere',pos=fmt(c),size=str(PADR),name=f'scrub_{i}',contype='16',
            conaffinity='47',friction='.28 .001 .0001',condim='3',solref='.025 1.0',
            solimp='.022 .105 .013',priority='1')
    if CLIP:
        from fingernail import attach
        attach(root,CLIP,recipe_data()['gripdb']['4'],NAIL_CENTER,H,toe=.0685,half=.0115)
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    assert m.nu==69 and m.neq==m.nmocap==0 and not m.ntendon and not m.nplugin
    assert m.njnt==69+count+1 and (m.jnt_type[69:]==mj.mjtJoint.mjJNT_FREE).all()
    assert np.array_equal(m.actuator_trnid[:,0],np.arange(69))
    return m
def robotstep(m,d,P):
    kp,kd=gains(m)
    tmp=np.zeros(m.nv)
    lo,hi=m.actuator_ctrlrange[:69].T
    damping=getattr(P,"damping",0.)
    braking=getattr(P,'braking',0.)
    feedback=hasattr(P,'force_gains')
    if feedback:
        kpf,kdf=P.force_gains
        padids=np.array([m.geom(g).name.startswith("scrub_") for g in range(m.ngeom)])
        disk=(m.geom_contype&127)==2
        pairs=padids[:,None]&disk[None,:]
        pairs|=pairs.T.copy()
        J=np.empty((3,m.nv));load=0.
        wrist=m.body('right_wrist_yaw_link').id
    for i in range(len(P.q)):
        mj.mj_step1(m,d)
        mj.mj_mulM(m,d,tmp,P.acc[i])
        raw=d.qfrc_bias[:69]+tmp[:69]+P.ff[i]+kp*(P.q[i]-d.qpos[:69])+kd*(P.v[i]-d.qvel[:69])
        if braking and .196<i*m.opt.timestep<.6:
            # Reduce proportional feedback under wrist speed saturation on the return.
            e=P.q[i,20]-d.qpos[20];ev=P.v[i,20]-d.qvel[20]
            k=min(1.,(i*m.opt.timestep-.196)/.022)
            raw[20]+=k*((braking-1.)*kp[20]*e+((damping or .67*math.sqrt(braking))-1.)*kd[20]*ev)
        if feedback and i<len(P.wet) and P.touch[i]>0.:
            # Apply corrections only through the seven torque-limited arm drives.
            w,T=wpose(d,'right')
            mj.mj_jac(m,d,J,None,w+T@(P.anchor-np.r_[0.,0.,PADZ]),wrist)
            e=load-P.wet[i]
            u=kpf*e-kdf*(J[2]@d.qvel)
            raw[42:49]+=J[2,42:49]*P.touch[i]*np.clip(u,-42.,42.)
        d.ctrl[:69]=np.clip(raw,lo,hi)
        mj.mj_step2(m,d)
        if feedback and i<len(P.wet) and P.touch[i]:
            g,h=d.contact.geom.T
            adr=d.contact.efc_address[pairs[g,h]]
            load=load*.68+.32*d.efc_force[adr[adr>=0]].sum()
        yield i
def init_full(m,P):
    d=mj.MjData(m)
    d.qpos[:69]=P.q[0]
    d.qpos[-7:]=P.foam
    mj.mj_forward(m,d)
    return d
