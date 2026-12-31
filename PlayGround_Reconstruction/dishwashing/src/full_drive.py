"""Joint-space throw and scrub program. All control outputs are motor torques."""
from full_station import *
from functools import lru_cache
import scipy.linalg
from scipy.ndimage import gaussian_filter1d
@lru_cache(None)
def basecfg():return recipe_data()
@dataclass
class Cycle:
    duration:float=.4166666666666667
    gap:float=0.
    grasp:float=8.
    offset:float=-.004
    lower:float=-.0006
    roll:float=.18
    pitch:float=-.23
    turn:float=0.
    reach:float=.166
    lift:float=.190
    dx:float=.047
    letgo:float=.229
    shift:float=.000
    lift_time:float=.198
    reset:float=.680
    depth:float=.0035
    stroke:float=.062
    reverse:bool=False
    x:float=.002
    y:float=-.012
    bow:float=.0
    taper:float=.001
    press:float=.003
    wipe:float=0.
    yaw:float=.71
    foam_preload:float=5.0
    tilt:float=0.
    shake:float=0.
    grabx:float=0.
    graby:float=0.
    extra:float=0.
    dodge:float=.039
    retract:float=.008
    push:float=.15
    flick:float=.0
    kick:float=.22
    snap:float=.55
    back:float=.67
    up:float=.86
    blur:float=.019
    follow_x:float=0.
    follow_y:float=0.
    turn_x:float=0.
    spin_y:float=0.
    lead:float=0.
    arch:float=0.
    rush:float=0.
    follow_z:float=0.
    leave:float=0.
    finish_s:float=0.
    damping:float=0.
    braking:float=0.
    smooth_return:float=0.
    kp_force:float=0.
    kd_force:float=0.
    pass_load:float=21.
    back_load:float=22.
    pass_aim:float=0.
    pressure:float=0.
    pressure2:float=0.
    pass_y:float=0.
    pass_s:float=.048
    pass_d:float=.007
    pass_t:float=0.
    pass_twist:float=0.
    drift_in:float=0.
    clear_in:float=0.
    clear_out:float=0.
    ease:float=0.
    settle_t:float=0.
    aim_x:float=0.
    aim_y:float=0.
    aim_z:float=0.
    def to_dict(self):return asdict(self)
@lru_cache(None)
def reference():
    return basecfg()['gripdb']['4'],basecfg()['foamdb']
def weight_n(c):return 10.
def plan(m,c,nohold=False,pad_offset=0.,center=AT,next_center=None):
    if next_center is None:next_center=center
    def origin(u):
        a=np.clip((u-.254)/.106,0.,1.)
        b=min(1.,max(0.,u/.048));w=b*b*(3.-2.*b)*(1.-a*a*(3.-2.*a))
        return center+(next_center-center)*(a*a*(3.-2.*a))+np.array([c.aim_x,c.aim_y,c.aim_z])*w
    if isinstance(c,dict):c=Cycle(**c)
    grip,foam=reference()
    d=station(m)
    anchor,angles,force=foam_grip(m,d,force=weight_n(c),foamdata=foam)
    g=left_grip(m,d,yaw=-.12,source=grip)
    if CLIP:
        from fingernail import fingers
        bias,op,wide=fingers(m,d,g,CLIP,NAIL_CENTER,H,close)
    else:bias,op,wide=close(m,d,g)
    closepose=hand_angles(g.q-.31*op,m)
    home=hand_angles(g.q+op*.64,m)
    apart=hand_angles(g.q+wide*1.15,m)
    q0=d.qpos[:69].copy()
    q0[22:42]=apart if nohold else home
    q0[49:]=angles
    period=.415
    n=round(c.duration/m.opt.timestep)
    t=np.arange(n)*period/n
    q=np.tile(q0,(n,1));ff=np.zeros_like(q)
    errs=[]
    # The final and initial arm knots are identical for all cycles.
    La=[(0,-.055,0.,0.,0.,.015),(.031,-.051,0.,0.,0.,.001),(.082,-.031,0.,0.,0.,c.lower),
        (.113,c.offset,0.,0.,0.,c.lower),(.132,c.offset,0.,0.,0.,c.lower),(.153,c.offset,0.,0.,0.,c.lower),
        (.197,c.offset,.17,c.push,c.kick,c.lower),(.244,c.offset,.56,.46,c.snap,0.),
        (.271,-.021,.32,.51,c.reset-.057,0.),(.321,-.054,-.29,.20,.32,.002),(.374,-.062,-.11,.024,.058,.003),
        (.415,-.055,0.,0.,0.,.015)]
    L=[];tl=[]
    for i,(time0,r,x,y,h,z) in enumerate(La):
        use=min(1.,max(0.,(time0-.031)/.059),max(0.,(.36-time0)/.079))
        pivot=rz(c.turn*h)@rx(c.roll*h)@ry(c.pitch*h+(c.flick if i==6 else c.flick*.42 if i==7 else 0.))
        if i in (6,7,8,9):
            pivot=ry(c.spin_y*{6:0.,7:1.,8:.82,9:.23}[i])@pivot
        effective=(.0 if i in (0,len(La)-1) else c.shift*use)
        pos=origin(time0)+np.array([x*c.dx+use*c.grabx,y*c.reach+use*c.graby,h*c.lift+z])+r*g.direction-pivot@g.offset
        # Keep the left hand outside the return sweep. Retreat after the release.
        pos-=g.direction*c.clear_in*{1:.45,2:1.,3:.18}.get(i,0.)
        pos+=np.array([-.77,-.65,.32])*c.clear_out*{7:.1,8:.52,9:1.,10:.36}.get(i,0.)
        # The robot can follow the rim into the throw and change the lateral direction.
        if i in (6,7,8,9):
            w={6:.0,7:.43,8:1.,9:.24}[i]
            pos+=np.array([c.follow_x*w+c.turn_x*{6:.72,7:1.,8:.47,9:.08}[i],c.follow_y*w,0.])
        if i in (6,7,8,9):
            pos[2]+=c.arch*{6:.20,7:1.,8:.96,9:.38}[i]
        if i==len(La)-1:d.qpos[15:22]=q0[15:22]
        qk,e=reach(m,d,'left',pos,pivot@g.T,seed=L[0] if L and i!=len(La)-1 else None)
        effective+=c.settle_t*{3:.4,4:.85,5:1.,6:1.,7:.65,8:.4,9:.21}.get(i,0.)
        effective-=c.rush*{6:.4,7:1.,8:.63}.get(i,0.)
        L.append(qk);tl.append(time0+effective);errs.append(e)
    ss=[(0,home,0.),(.101,home,0.),(.140,closepose,1.),(.16,closepose,1.),(c.letgo,closepose,1.),
        (c.letgo+.023,hand_angles(g.q+wide*.73,m),0.),(.338,hand_angles(g.q+wide*.48,m),0.),(.405,home,0.),(.415,home,0.)]
    def settle(u):return min(1.,max(0.,u/.085),max(0.,(.386-u)/.070))
    ts=[u+c.shift*settle(u)+c.settle_t*settle(u) for u,a,b in ss]
    fp=[np.r_[apart if nohold else value,bias*(0 if nohold else f*c.grasp)] for u,value,f in ss]
    # From the outside edge of the stack, across the centre and upward while the left hand tosses.
    shape=[(0.,.010,.040,.0017,0.),(.029,-.049,-.049,.002,.38),(.050,-.033,-.042,.0,1.),
        (.100,.012,.001,.0,1.),(.136,.052,.036,.0,1.),(.155,.058,.040,.002,1.),
        (.194,.045,.021,.026,1.),(.230,.016,-.010,.065,1.),(.267,-.024,-.041,.083,1.),
        (.306,-.043,-.055,.073,1.),(.35,.008,-.013,.048,.40),(.392,.009,.031,.015,0.),(.415,.010,.040,.0017,0.)]
    if c.reverse:
        shape=[(0.,.056,-.002,.022,0.),(.029,.051,.012,.004,.38),(.050,.039,.026,.0,1.),
            (.100,-.004,-.003,.0,1.),(.136,-.052,-.036,.0,1.),(.155,-.058,-.040,.002,1.),
            (.194,-.063,-.044,.031,1.),(.230,-.021,-.033,.073,1.),(.267,.009,-.004,.098,1.),
            (.306,.063,.027,.074,1.),(.35,.076,.024,.042,.5),(.392,.060,.002,.027,0.),(.415,.056,-.002,.022,0.)]
    # Cross the far side first, then cover the near edge. Only wrist IK targets change.
    if c.pass_y:
        shape=shape[:1]+[(.020,0.,0.,0.,0.),(.036,0.,0.,0.,0.),(.056,0.,0.,0.,0.),
            (.074,0.,0.,0.,0.),(.097,0.,0.,0.,0.),(.136,0.,0.,0.,0.),(.156,0.,0.,0.,0.)]+shape[6:]
    right=[];tr=[]
    for i,(u,x,y,h,s) in enumerate(shape):
        if c.pass_y and i>=8:i-=2
        elif c.pass_y and 1<=i<=7:i+=19
        if 2<=i<=5:
            a=[-.88,-.035,.81,1.][i-2]
            v=rz(c.yaw)@np.array([(-1. if c.reverse else 1.)*c.stroke*a,c.bow*(1.-a*a),0.])
            v+=rz(c.yaw)[:,1]*c.drift_in*[1.,.72,.23,0.][i-2]
            x,y=v[0]+c.x,v[1]+c.y
            # Vary the heading on entry. Keep the trailing edge clear of the other hand.
            x+=c.lead*[.70,.88,.37,0][i-2]
            y-=c.lead*[.75,.92,.40,0][i-2]
            h+=c.leave*[-.22,.0,.58,1.][i-2]
            h+=(c.taper*a-c.depth+pad_offset-c.press*(1-a*a))
        if i==1:h+=pad_offset*.5+.002
        if 6<=i<=10:
            h+=c.extra*(s if i>6 else .5)
            w=[.55,1.,.82,.40,.09][i-6]
            x+=c.retract*w
            y-=c.dodge*w
        # As the centre drops below the front stacks, bring the sponge in above the lip.
        # Keep both endpoints shared with the neighbouring stroke.
        step_index=round((TOPZ-center[2])/PITCH)
        def entry_bias(k):
            return np.zeros(3)
        a=entry_bias(step_index)
        b=entry_bias(step_index+1)
        if i in (0,1,10,11,12):
            x,y,h=np.array([x,y,h])+(a if i<2 else b*.57 if i==10 else b)
        if i>=20:
            ii=i-20
            slide=[.021,.000,-c.pass_s,-.037,-.007,.80*c.stroke,c.stroke][ii]
            side=[c.pass_y,c.pass_y*.90,c.pass_y*.32+c.pass_twist,-.014-c.lead,-.016-c.lead,-.010-c.lead*.56,-.009][ii]
            v=rz(c.yaw)@np.array([slide,side+c.pass_aim*[0.,.55,1.,.44,.0,.0,.0][ii],0.])
            x,y=v[0]+c.x,v[1]+c.y
            h=[-.74*c.pass_d,-c.pass_d,-c.pass_d*.66,-.30*c.depth,-.76*c.depth,-c.press,-c.press*.93+c.leave][ii]
            s=[.7,1.,1.,1.,1.,1.,1.][ii]
            h+=pad_offset
            u+=c.pass_t*[.42,.8,1.,.86,.69,.43,.2][ii]
        if step_index>=16:
            if i==1:x+=.009;y+=.012;h+=.003
            if i==2:x+=.010;y+=.009;h+=.0008
        T=rz(.71+(c.yaw-.71)*s)@rx(c.tilt*s)@ry(c.shake*h*7.)
        base=origin(u)
        pos=base+[x,y,H+PADZ+h]-T@anchor
        if i==12:d.qpos[42:49]=q0[42:49]
        qk,e=reach(m,d,'right',pos,T,seed=right[0] if right and i!=len(shape)-1 else None)
        right.append(qk);tr.append(u+c.wipe*s*(min(1.,u/.125)));errs.append(e)
    for col,j,a in [(slice(15,22),tl,L),(slice(42,49),tr,right)]:
        path=CubicSpline(j,a,bc_type='clamped')(t)
        smooth=gaussian_filter1d(path, (.011 if col.start==42 else .010)/m.opt.timestep,axis=0,mode='nearest')
        tol=np.clip(np.minimum(t,period-t)/.022,0.,1.)[:,None]
        q[:,col]=smooth*tol+path*(1.-tol)
        if col.start==15:
            # Avoid an abrupt wrist reversal at the top of the throw.
            for lane,scale in [(20,c.back),(15,c.up)]:
                w=np.clip((t-.178)/.058,0.,1.)*np.clip((.37-t)/.055,0.,1.)
                w=w*w*(3.-2.*w)
                q[:,lane]+=w*(q[0,lane]-q[:,lane])*(1.-scale)
                q[:,lane]+=w*(gaussian_filter1d(q[:,lane],c.blur/m.opt.timestep)-q[:,lane])
    if c.follow_z:
        # Shoulder pitch follow-through in joint space during the finger release.
        pulse=np.clip((t-.164-c.shift)/.078,0.,1.)*np.clip((.351-t+c.shift)/.085,0.,1.)
        pulse=pulse**3*(10.-15.*pulse+6.*pulse*pulse)
        q[:,15]-=c.follow_z*pulse
    if c.smooth_return:
        blend=np.clip((t-.190)/.065,0,1)
        blend=(blend*blend*(3.-2.*blend))[:,None]
        for ids in [slice(15,22)]:
            # Ease the reversal and remove the intermediate backswing.
            first=int(np.searchsorted(t,.195))
            a=np.clip((t-.195)/(.415-.195),0.,1.)
            a=(a*a*(3.-2.*a))[:,None]
            goal=(1.-a)*q[first,ids]+a*np.asarray(L[-1])
            q[:,ids]+=blend*c.smooth_return*(goal-q[:,ids])
    x=PchipInterpolator(ts,fp)(t)
    q[:,22:42]=x[:,:20];ff[:,22:42]=x[:,20:]
    ff[:,49:]=force
    if c.pressure:
        # Convert desired scrub effort to joint torques at the wrist.
        J=np.zeros((3,m.nv))
        take=np.unique(np.r_[np.arange(0,.19,.01),.2])
        feed=[]
        for u in take:
            d.qpos[:69]=q[min(n-1,int(u*n/period))]
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            w,T=wpose(d,'right')
            mj.mj_jac(m,d,J,None,w+T@anchor-np.r_[0.,0.,PADZ],m.body('right_wrist_yaw_link').id)
            feed.append(J[2,42:49].copy())
        load=np.interp(t,[0.,.009,.039,.061,.081,.120,.141,.178],[0.,c.pressure,c.pressure,c.pressure*.34,0.,c.pressure2,c.pressure2*.75,0.])
        ff[:,42:49]-=load[:,None]*CubicSpline(take,feed)(np.minimum(t,.2))
    end=q0.copy()
    end[15:22]=L[-1]
    end[42:49]=right[-1]
    if c.gap:
        k=round(c.gap/m.opt.timestep)
        q=np.vstack([q,np.tile(end,(k,1))]);ff=np.vstack([ff,np.tile(ff[0],(k,1))])
    # Include endpoint when taking derivatives, stop at the common dwell.
    z=concatenate(m,q,ff,errs,end)
    z.end=end
    z.braking=c.braking
    z.damping=c.damping
    if c.kp_force:
        z.wet=np.interp(t,[0.,.015,.048,.075,.11,.139,.164],[0.,c.pass_load,c.pass_load,c.back_load,c.back_load,c.back_load*.7,0.])
        z.touch=np.minimum(1.,z.wet/10.)
        z.force_gains=(c.kp_force,c.kd_force)
    z.anchor=anchor
    d.qpos[:69]=q[0];mj.mj_kinematics(m,d)
    w,T=wpose(d,'right')
    z.foam=np.r_[w+T@anchor,quat(T)]
    return z
def concatenate(m,q,ff,errs=(),end=None):
    if end is None:end=q[0]
    z=prepare(m,np.vstack([q[0],q,end,end]),ff,errs)
    z.q=q;z.v=z.v[1:len(q)+1];z.acc=z.acc[1:len(q)+1]
    return z
def hold(m,p,duration):
    out=prepare(m,np.tile(p.q[0],(round(duration/m.opt.timestep),1)),np.tile(p.ff[0],(round(duration/m.opt.timestep),1)))
    out.foam=p.foam;out.anchor=p.anchor
    return out
