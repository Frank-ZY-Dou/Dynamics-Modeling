"""Forward production run, deterministic rerun and physical counterfactuals."""
from full_pauses import *
from full_clean import groups,pad_hit
from pathlib import Path
import argparse
FPS=30
COUNT=350
STRIDE=round(1./DT/FPS)
ORIGIN=round((PRE+.376)/DT)-150  # expose 2.5 frames earlier, same cadence and camera samples
END=ORIGIN+STRIDE*COUNT
def programs(m,opts):
    p=plan(m,Cycle())
    yield -1,hold(m,p,PRE)
    for j,c in enumerate(opts):
        p=program(m,j,Cycle(**c))
        yield j,p
    tail=END-round(PRE/DT)-sum(round(command(j,Cycle(),True).duration/DT)+round(timing(j)[1]/DT) for j in range(DISHES))
    if len(opts)==DISHES:yield DISHES,pause(m,p,18,tail*DT)
def park(p,home,what):
    if what=='right' and hasattr(p,'force_gains'):delattr(p,'force_gains')
    q=slice(15,42) if what=='left' else slice(42,69)
    for k in ('q','ff'):getattr(p,k)[:,q]=getattr(home,k)[0,q]
    for k in ('v','acc'):getattr(p,k)[:,q]=0.
def integrate(path,opts,mode='both'):
    m=station_model()
    p=plan(m,Cycle())
    d=init_full(m,p)
    assert d.time==0 and np.array_equal(d.qpos[69:-7],m.qpos0[69:-7])
    q=np.zeros((END+1,m.nq));v=np.zeros((END+1,m.nv));U=np.zeros((END,m.nu))
    q[0]=d.qpos;v[0]=d.qvel
    off=0;markers=[]
    if mode=='raised':
        q0=p.q[0].copy()
        u=station(m);u.qpos[:69]=q0;mj.mj_kinematics(m,u)
        center,rot=wpose(u,'right')
        target,_=reach(m,u,'right',center+[-.031,-.06,.107],rot)
        parked=hold(m,p,PRE)
        parked.q[:,42:49]=target
    for j,piece in programs(m,opts):
        if mode=='raised':
            if j>=0:park(piece,parked,'right')
            else:
                # Keep the same initial state, then lift the sponge clear during the lead-in.
                ramp=np.clip(np.arange(len(piece.q))*DT/.227,0.,1.)
                u=ramp**3*(10.-15.*ramp+6.*ramp**2)
                piece.q[:,42:49]+=u[:,None]*(target-q0[42:49])
                piece=prepare(m,piece.q,piece.ff)
        elif mode in ('left','right') and j>=0:park(piece,p,mode)
        markers.append(off)
        for i in robotstep(m,d,piece):
            U[off]=d.ctrl
            q[off+1]=d.qpos
            v[off+1]=d.qvel
            off+=1
        if j>=0:
            ix=69+min(j,DISHES-1)*7
            print('roll',j,off,np.round(q[off,ix:ix+3]*1e3).astype(int),flush=True)
    assert not sum(z.number for z in d.warning)
    assert np.isfinite(q).all()
    if len(opts)==DISHES:assert off==END
    if mode=='both':
        np.savez(path/'state.npz',q=q[:off+1],v=v[:off+1],control=U[:off],dt=DT,
                 markers=markers,origin=ORIGIN,frames=COUNT)
    return q[:off+1],v[:off+1],U[:off],markers
def replay_check(m,raw,indices=None):
    # Start from one initial state. Never impose any part of the ensuing state.
    assert m.opt.cone==mj.mjtCone.mjCONE_ELLIPTIC
    q=raw['q'];v=raw['v'];U=raw['control']
    d=mj.MjData(m)
    d.qpos[:]=q[0];d.qvel[:]=v[0]
    assert np.array_equal(d.qpos[69:-7],m.qpos0[69:-7]) and not d.qvel.any()
    mj.mj_forward(m,d)
    ids=groups(m)
    L=m.body('right_wrist_yaw_link').id
    hold=plan(m,Cycle()).anchor
    N=len(U)
    # normal forces in newtons. All surfaces are included for the flight veto.
    dish=np.zeros((N,COUNT_PLATES,8))
    hand=np.zeros((N,10))
    hits=[[] for j in range(COUNT_PLATES)]
    depth=np.zeros((N,4))
    # Raw narrow-phase contact flags include zero-load touches.
    touches=np.zeros((N,COUNT_PLATES),dtype=np.uint8)
    mask_bits=np.zeros(m.ngeom,dtype=np.uint8)
    for k,h0 in enumerate((4,8,16,32)):
        mask_bits[ids.groups==h0]=1<<k
    h_real=np.zeros((N,COUNT_PLATES))
    supports=np.zeros((N,COUNT_PLATES))
    floorid=m.geom("sink_floor").id
    eq=ev=ea=ef=err=0.
    grav=m.body_gravcomp
    assert not grav.any() and np.all(m.actuator_trntype==mj.mjtTrn.mjTRN_JOINT)
    assert np.all(U>=m.actuator_ctrlrange[:,0]) and np.all(U<=m.actuator_ctrlrange[:,1])
    total_forces=np.zeros((N,COUNT_PLATES+1,3))
    by_hand=np.zeros_like(total_forces)
    obj=ids.plate.copy()
    obj[m.geom_bodyid==ids.foam]=COUNT_PLATES
    for t,ctrl in enumerate(U):
        d.ctrl[:]=ctrl
        assert m.nu==69 and not m.neq and not m.nmocap
        mj.mj_step(m,d)
        eq=max(eq,np.max(abs(d.qpos-q[t+1])))
        ev=max(ev,np.max(abs(d.qvel-v[t+1])))
        ea=max(ea,np.max(abs(d.qfrc_actuator[69:])),np.max(abs(d.xfrc_applied)),np.max(abs(d.qfrc_applied)))
        g=d.contact.geom
        a,b=g.T
        p=ids.plate[g]
        adr=d.contact.efc_address
        n=np.where(adr>=0,d.efc_force[adr],0.)
        neighbours=(p.min(axis=1)>=0)&(abs(p[:,0]-p[:,1])==1)
        np.add.at(supports[t],p[neighbours].min(axis=1),n[neighbours])
        ground=(g==floorid).any(axis=1)&(p==COUNT_PLATES-1).any(axis=1)
        supports[t,-1]=n[ground].sum()
        if t%600==0:
            f=np.zeros(6)
            for k in range(len(n)):
                mj.mj_contactForce(m,d,k,f)
                assert abs(f[0]-n[k])<1.e-8
        assert not np.any(d.qfrc_passive[69:])
        # Sum all solved contact vectors independently of generalized body forces.
        mask=(adr>=0)&(obj[g].max(axis=1)>=0)
        f=d.efc_force[adr[mask,None]+np.arange(3)]
        vec=np.einsum('ni,nij->nj',f,d.contact.frame[mask].reshape(-1,3,3))
        for u,sgn in ((0,-1),(1,1)):
            num=obj[g[mask,u]]
            left=ids.groups[g[mask,1-u]]==4
            ok=num>=0
            np.add.at(total_forces[t],num[ok],sgn*vec[ok])
            np.add.at(by_hand[t],num[ok&left],sgn*vec[ok&left])
        err=max(err,np.max(abs(total_forces[t]-d.qfrc_constraint[69:].reshape(-1,6)[:,:3])))
        total=dish[t]
        for side in (0,1):
            z=p[:,side];ok=z>=0
            total[:,0]+=np.bincount(z[ok],n[ok],minlength=COUNT_PLATES)
        types=ids.groups[g]
        # Align the object pair. A dish may not always be the first geometry.
        left,right=types[:,0],types[:,1]
        isplate=(p>=0).any(axis=1)
        issp=(types==16).any(axis=1)
        isl=(types==4).any(axis=1)
        isr=(types==8).any(axis=1)
        pad=ids.pad[g].any(axis=1)
        a_sp=issp&isr
        h=hand[t]
        h[0]=n[a_sp&ids.right_thumb[g].any(1)].sum()
        h[1]=n[a_sp&ids.right_finger[g].any(1)].sum()
        h[2]=n[a_sp].sum()
        h[3:6]=d.xmat[L].reshape(3,3).T@(d.xpos[ids.foam]-d.xpos[L])-hold
        h[6]=n[isl&isr].sum()
        h[7]=n[isl&issp].sum()
        h[8]=n[(isl|isr)&((types==1).any(axis=1))].sum()
        h[9]=n[isplate&((types==32).any(axis=1))].sum()
        dist=d.contact.dist
        for col,sel in enumerate([isplate&~pad,isplate&pad,~isplate&issp,~isplate&~issp]):
            depth[t,col]=-dist[sel].min(initial=0)
        for k in np.flatnonzero(isplate&(isl|issp|isr|(types==32).any(1))):
            x,y=g[k]
            if ids.plate[x]<0:x,y=y,x
            j=ids.plate[x];force=n[k]
            z=total[j]
            touches[t,j]|=mask_bits[y]
            h_real[t,j]+=force
            if isl[k]:
                z[1]+=force
                if ids.face[x]:
                    b=m.geom_bodyid[x]
                    hgt=d.xmat[b,[2,5,8]]@(d.contact[k].pos-d.xpos[b])
                    if ids.thumb[y] and hgt<-.0015:z[2]+=force
                    if ids.finger[y] and hgt>.0015:z[3]+=force
            elif issp[k]:
                z[4]+=force
                if ids.face[x] and ids.pad[y] and force>.006:
                    point=pad_hit(m,d,t,x,y,j,d.contact[k].pos,force,dist[k],v[t])
                    if point is not None:
                        hits[j].append(point)
                        z[5]+=force
                        z[6]+=force*point[-1]
            else:z[7]+=force
        if t%3600==0:print('replay',t,eq,ev,ea,ef,flush=True)
    metrics=dict(steps=N,dt=DT,q_error=eq,v_error=ev,uncommanded_force_max=ea,
                 max_contact_force_error_N=err,net_impulse_left_Ns=by_hand.sum(0)*DT,net_impulse_all_Ns=total_forces.sum(0)*DT,
                 gravity=m.opt.gravity,free_mass=m.body_mass[m.jnt_bodyid[69:]],mujoco=mj.__version__,warnings=sum(z.number for z in d.warning),nq=m.nq,nv=m.nv,motors=m.nu,
                 equalities=m.neq,mocap=m.nmocap,tendons=m.ntendon)
    return metrics,dish,hand,depth,hits,supports,touches,h_real
def check(path):
    m=station_model()
    with np.load(path/'state.npz') as raw:
        metrics,dish,hand,depth,hits,supports,touches,h_real=replay_check(m,raw)
    (path/'replay.json').write_text(pack(metrics))
    np.savez_compressed(path/'contacts.npz',dish=dish,hand=hand,depth=depth,supports=supports,touches=touches,agent_force=h_real,
        **{'spots%d'%j:np.asarray(h).reshape(-1,6) for j,h in enumerate(hits)})
    print(metrics)
    assert metrics['q_error']<1e-9 and metrics['v_error']<1e-8 and not metrics['uncommanded_force_max'] and not metrics['warnings'] and metrics['max_contact_force_error_N']<1.e-7
def interventions(path):
    opts=json.loads((path/'commands.json').read_text())[:1]
    summary={}
    for mode in ('left','right','raised'):
        q,v,U,marks=integrate(path,opts,mode)
        met,forces,h,depth,spots,*_=replay_check(station_model(),dict(q=q,v=v,control=U))
        summary['park_'+mode]=dict(peak_mm=(q[:,71].max()-TOPZ)*1000,
                rear_mm=q[:,70].max()*1e3,sliding_contacts=len(spots[0]),max_hand_N=forces[:,0,1].max(),
                opposed_ms=np.sum((forces[:,0,2]>.1)&(forces[:,0,3]>.1))*1000*DT)
    (path/'controls.json').write_text(pack(summary))
    print(summary)
if __name__=='__main__':
    path=Path(sys.argv[1]);what=sys.argv[2]
    if what=='record':integrate(path,json.loads((path/'commands.json').read_text()))
    elif what=='replay':check(path)
    elif what=='controls':interventions(path)
    else:raise ValueError(what)
