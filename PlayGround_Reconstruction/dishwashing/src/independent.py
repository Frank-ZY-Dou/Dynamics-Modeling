"""One-pass motor-only reconstruction of the free bodies and the chosen support geometry."""
from full_record import *
def verify(p):
    m=station_model();d=mj.MjData(m)
    raw=np.load(p/'state.npz');q=raw['q'];v=raw['v'];u=raw['control']
    assert len(q)==END+1 and len(u)==END and np.isfinite(q).all()
    assert m.nu==69 and m.nq==69+(COUNT_PLATES+1)*7 and not m.neq and not m.nmocap
    assert not m.body_gravcomp.any() and m.opt.gravity[2]==-9.81
    assert (m.actuator_trnid[:,0]==np.arange(69)).all()
    specs=[]
    for j in range(COUNT_PLATES):
        k=69+j
        assert int(m.jnt_type[k])==int(mj.mjtJoint.mjJNT_FREE)
        assert m.body(m.jnt_bodyid[k]).name==f'plate{j}'
        assert m.body_parentid[m.jnt_bodyid[k]]==0
        assert not m.jnt_limited[k]
        assert np.all(d.qpos[69+7*j:76+7*j]==q[0,69+7*j:76+7*j])
        specs.append(float(m.body_mass[m.jnt_bodyid[k]]))
    d.qpos[:69]=q[0,:69];d.qpos[-7:]=q[0,-7:]
    mj.mj_forward(m,d)
    error=ve=act=0.
    for i,t in enumerate(u):
        d.ctrl[:]=t
        mj.mj_step(m,d)
        error=max(error,np.max(abs(d.qpos-q[i+1])))
        ve=max(ve,np.max(abs(d.qvel-v[i+1])))
        act=max(act,np.max(abs(d.qfrc_actuator[69:])),np.max(abs(d.qfrc_applied)),np.max(abs(d.xfrc_applied)))
    assert not sum(z.number for z in d.warning) and error<1e-9 and ve<1.e-8 and act==0
    print('motor replay',error,ve,act)
    opts=json.loads((p/'commands.json').read_text())
    assert len(opts)==DISHES
    z=init_full(m,plan(m,Cycle()))
    assert (z.qpos==q[0]).all()
    offset=0
    for j,piece in programs(m,opts):
        for i in robotstep(m,z,piece):
            assert np.array_equal(z.ctrl,u[offset])
            offset+=1
        assert np.array_equal(z.qpos,q[offset])
        print(j,offset)
    assert offset==END
    report=dict(steps=offset,max_position_error=float(error),max_velocity_error=float(ve),max_external_or_prop_motor_force=float(act),
        identical_control_steps=offset,dish_count=len(specs),actuator_count=m.nu,free_joints=COUNT_PLATES+1,unsupported_constraints=m.neq,
        fixed_floor=bool(m.geom_bodyid[m.geom('sink_floor').id]==0),gravity=m.opt.gravity.tolist(),dish_mass_kg=specs,
        left_front_stack_height_m=FRONT_LEFT,rear_floor_z_m=TUB)
    (p/'independent.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':verify(Path(sys.argv[1]))
