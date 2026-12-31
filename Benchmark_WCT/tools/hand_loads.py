#!/usr/bin/env python3
"""RobotWCT hand-load study. Run from Benchmark_WCT, see docs/HARDWARE.md.
No weights, recordings or actions change. Per-hand forces are in world axes.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

import mujoco as mj
import numpy as np

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / 'benchmark'), str(ROOT / 'humanoid')]
import play
import svm
import hands

EXAMS = ('search', 'edger', 'hider', 'percher', 'still', 'wander')
SIDES = ('left', 'right')


def dump(folder, file, rows):
    name = folder / file
    with name.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(name.name, len(rows), hashlib.sha256(name.read_bytes()).hexdigest(), flush=True)


def wrench(m, d, i, hand):
    """Force on hand and external moment about the wrist-yaw link origin."""
    c = d.contact[i]
    local = np.zeros(6)
    mj.mj_contactForce(m, d, i, local)
    basis = c.frame.reshape(3, 3).T
    if c.geom1 == hand:
        local *= -1
    f, t = basis @ local[:3], basis @ local[3:]
    return f, t + np.cross(c.pos - d.xpos[m.geom_bodyid[hand]], f)


class ContactMeter:
    def __init__(self):
        self.steps = 0
        self.readings = []

    def sample(self, m, d):
        if not self.steps:
            self.dt = m.opt.timestep
            self.hands = {m.geom(f'{role}/{s}_hand_collision').id: (role,s)
                          for role in ('chaser','evader') for s in SIDES}
            self.bodies = [m.body(int(body)).name.split('/')[0] for body in m.geom_bodyid]
            self.names = [m.geom(i).name for i in range(m.ngeom)]
        k = self.steps
        self.steps += 1
        for i, (a, b) in enumerate(d.contact.geom.tolist()):
            if a not in self.hands and b not in self.hands:
                continue
            for g, other in ((a,b),(b,a)):
                if g not in self.hands or d.contact[i].efc_address < 0:
                    continue
                role, s = self.hands[g]
                owner = self.bodies[other]
                if owner == role:
                    continue
                if owner in ('chaser','evader'):
                    kind = 'opponent'
                elif m.geom_type[other] == mj.mjtGeom.mjGEOM_PLANE or self.names[other] == 'floor':
                    kind = 'floor'
                else:
                    kind = 'arena'
                f, t = wrench(m, d, i, g)
                if np.linalg.norm(f) > 1e-8:
                    self.readings.append((k,role,s,kind,self.names[other],f,t))

    def episodes(self, name, label, cutoff):
        # One sample per hand and contact category. Combine simultaneous forces as vectors.
        # Use only complete physics intervals ending at or before the official verdict.
        groups = {}
        for k,role,s,kind,geom,f,t in self.readings:
            if (k+1)*self.dt > cutoff + 1e-9:
                continue
            row = groups.setdefault((role,s,kind), {})
            if k not in row:
                row[k] = [np.zeros(3),np.zeros(3),set()]
            row[k][0] += f
            row[k][1] += t
            row[k][2].add(geom)
        events = []
        for (role,s,kind),row in sorted(groups.items()):
            at = np.array(sorted(row))
            for ks in np.split(at, np.nonzero(np.diff(at)>1)[0]+1):
                fs = np.array([row[k][0] for k in ks])
                ts = np.array([row[k][1] for k in ks])
                names = sorted(set().union(*(row[k][2] for k in ks)))
                mag = np.linalg.norm(fs,axis=1)
                events.append(dict(exam=name,game=label,role=role,side=s,kind=kind,geom='|'.join(names),
                    start_s=ks[0]*self.dt, steps=len(ks), peak_N=mag.max(),
                    peak_s=ks[mag.argmax()]*self.dt, impulse_Ns=np.linalg.norm(fs.sum(axis=0))*self.dt,
                    moment_Nm=np.linalg.norm(ts,axis=1).max()))
        return events


def replay(job):
    record, assets = job
    r = json.loads(record.read_text())
    assert r['game'] == 2 and r['arena'] == 'wct_quad_v4' and r['track'] == 'global'
    settings = dict(assets=assets, track=r['track'], keep_pictures=False, arena=str(play.ARENA),
                    clock=r.get('clock'), seconds=r['limit'], draw=r.get('draw'))
    entry = dict(brain=r['brain'], cerebellum={k:play.recorded_under(v,{}) for k,v in r['cerebellum'].items()})
    meter = ContactMeter()
    step = mj.mj_step2

    def measure(m,d):
        step(m,d)
        meter.sample(m,d)

    with tempfile.TemporaryDirectory() as out:
        mj.mj_step2 = measure
        try:
            got = play.game_job((out,r['label'],r['index'],r['chaser'],r['evader'],r['seed'],
                                 {},str(record.parent),settings,entry))
        finally:
            mj.mj_step2 = step
    if 'error' in got or not got.get('replay',{}).get('exact'):
        raise ValueError((r['label'],got.get('error',got.get('replay'))))
    end = float(got['summary']['seconds'])
    assert meter.dt == .005 and meter.steps*meter.dt >= end-1e-8
    name = record.parent.name
    events = meter.episodes(name, r['label'], end)
    return (dict(exam=name,game=r['label'],seed=r['seed'],seconds=end,solver_steps=meter.steps,
                 outcome=got['summary']['outcome'],states_sha256=got['states_sha256'],events=len(events),
                 arena_peak_N=max((x['peak_N'] for x in events if x['kind']=='arena'),default=0.)), events)


def matches(args):
    jobs = []
    for name in EXAMS:
        games = sorted((ROOT/'records'/'exam'/name).glob('g*.result.json'))
        if len(games)!=32:
            raise ValueError(f'Expected all 32 games of {name}')
        jobs.extend((g,str(args.assets)) for g in games)
    if args.smoke:
        jobs = jobs[::32]
    rows,events = [],[]
    with multiprocessing.get_context('spawn').Pool(args.workers) as pool:
        for game,contacts in pool.imap(replay, jobs):
            rows.append(game)
            events.extend(contacts)
            if len(rows)%8==0 or args.smoke:
                print('exact replays',len(rows),'hand events',len(events),flush=True)
    dump(args.out, 'games.csv', rows)
    if events:
        dump(args.out, 'contacts.csv', events)


def make_world(release, height, dt):
    spec = svm.boxes_spec([])
    spec.worldbody.add_geom(name='bar', type=mj.mjtGeom.mjGEOM_CAPSULE,
        size=[0.024, 0., 0.], fromto=[0., -1., height, 0., 1., height])
    return svm.build(release, spec, ('g1',), timestep=dt, hands=('g1',))[0]


def poses(release, roll=.64, span=None):
    """Use the grid in humanoid/hands.py with separated hands. Reject any initial contact."""
    w = make_world(release, 4., .005)
    w.place('g1', 0., 0., 0.)
    a, d, m = w.pilots['g1'].at, w.data, w.model
    balls = hands.Hands(m,'g1').ball
    joints = list(release.meta['joint_names'])
    q = d.qpos[a.qpos].copy()
    def sample(shoulder,elbow):
        for s in SIDES:
            q[joints.index(f'{s}_shoulder_pitch_joint')] = shoulder
            q[joints.index(f'{s}_shoulder_roll_joint')] = roll if s == 'left' else -roll
            q[joints.index(f'{s}_elbow_joint')] = elbow
            for j in ('shoulder_yaw','wrist_roll','wrist_pitch','wrist_yaw'):
                q[joints.index(f'{s}_{j}_joint')] = 0.
        d.qpos[a.qpos] = q
        mj.mj_forward(m,d)
        return d.geom_xpos[balls].mean(0) - d.qpos[a.root_qpos:a.root_qpos+3]
    ss = np.linspace(*m.joint('g1/left_shoulder_pitch_joint').range,60)
    lo,hi = m.joint('g1/left_elbow_joint').range
    top = max(((s,e) for s in ss for e in np.linspace(lo,hi,40)),key=lambda se:sample(*se)[2])
    start_roll = roll
    for bend in (0,45,90):
        roll = start_roll
        e = top[1] - np.radians(bend)
        if e < lo:
            e = top[1] + np.radians(bend)
        def offset(s):
            v = sample(s,e)
            return abs(v[0]) + 5*(v[2] < .2)
        s = min(ss,key=offset)
        if span is not None:
            low,high=.32,1.2
            for _ in range(28):
                roll = (low+high)/2
                sample(s,e)
                if d.geom_xpos[balls[0],1] - d.geom_xpos[balls[1],1] < span:
                    low = roll
                else:
                    high = roll
        up = sample(s,e)
        # Leave 5 mm of air between hand and tube. The benchmark closes within 20 mm.
        z0 = 1.0
        height = release.stance[2] + z0 + up[2] + m.geom_size[balls[0],0] + .024 + .005
        yield bend,q.copy(),-up[0],z0,height


def trial(w, pose, active, speed, tau, trace, trip=None):
    bend,q,x,z0,height = pose
    a,m,d = w.pilots['g1'].at,w.model,w.data
    dt = float(m.opt.timestep)
    mj.mj_resetData(m,d)
    w.place('g1', x, 0., 0., z=z0)
    d.qpos[a.qpos] = d.ctrl[a.actuator] = q
    d.qvel[a.root_dof+2] = -speed
    pair = hands.Hands(m,'g1')
    bar = m.geom('bar').id
    m.eq_solref[pair.hold,0] = tau
    w.settle()
    gap = np.array([mj.mj_geomDistance(m,d,g,bar,.03,None) for g in pair.ball])
    span = d.geom_xpos[pair.ball[0],1] - d.geom_xpos[pair.ball[1],1]
    assert d.ncon == 0 and span > .16 and np.max(np.abs(d.actuator_force)) < 1.e-6
    assert np.all(d.qpos[7:] >= m.jnt_range[1:,0]) and np.all(d.qpos[7:] <= m.jnt_range[1:,1])
    assert gap.min() >= 0 and gap.max() <= hands.REACH, gap
    closed = [s[0] in active for s in SIDES]
    pair.set(m,d,closed)
    assert np.array_equal(d.eq_active[pair.hold],closed)
    mask = np.asarray(closed)
    # Static controls for a moving, floating body. Activate the point grips once, at t=0.
    count = round((3. if speed == 0 else .50)/dt)
    if trip is not None:
        count = round(.50/dt)
    release_ms = None
    initial_z = d.subtree_com[0,2]
    forces = np.zeros((count,2,3))
    moments = np.zeros_like(forces)
    stretch = np.zeros((count,2))
    motors = np.zeros((count,2,7))
    external = np.zeros(count)
    other = np.zeros(count)
    root_error = 0.
    order = ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')
    actuators = np.array([[m.actuator('g1/'+s+'_'+name+'_joint').id for name in order] for s in SIDES])
    limits = m.actuator_forcerange[actuators,1]
    assert np.all(limits>0)
    mass = mj.mj_getTotalmass(m)
    bodies = m.geom_bodyid[pair.ball]
    state = mj.MjData(m)
    for k in range(count):
        mj.mj_step(m,d)
        if k+1 == round(.10/dt):
            state.qpos[:] = d.qpos
            state.qvel[:] = d.qvel
            mj.mj_forward(m,state)
            mj.mj_subtreeVel(m,state)
            vz100 = state.subtree_linvel[0,2]
        # A connect constraint on body 1 and the world has three Cartesian rows.
        for j in np.flatnonzero(mask):
            if release_ms is not None:
                continue
            eq = pair.hold[j]
            idx = np.flatnonzero((d.efc_type==mj.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id==eq))
            assert len(idx)==3
            f = d.efc_force[idx]
            forces[k,j] = f
            stretch[k,j] = np.linalg.norm(d.efc_pos[idx])
            moments[k,j] = np.cross(d.geom_xpos[pair.ball[j]]-d.xpos[bodies[j]],f)
        motors[k] = d.actuator_force[actuators]
        # Compare the whole-body external force with the three root translation rows.
        for i, (u,v) in enumerate(d.contact.geom.tolist()):
            if d.contact[i].efc_address < 0 or (m.geom_bodyid[u]==0)==(m.geom_bodyid[v]==0):
                continue
            robot = v if m.geom_bodyid[u]==0 else u
            force, moment = wrench(m,d,i,robot)
            external[k] += np.linalg.norm(force)
            if robot in pair.ball:
                j = pair.ball.index(robot)
                forces[k,j] += force
                moments[k,j] += moment
            else:
                other[k] += np.linalg.norm(force)
        root = d.qfrc_constraint[a.root_dof:a.root_dof+3]
        if other[k] < 1e-8:
            root_error = max(root_error,np.linalg.norm(root-forces[k].sum(0)))
        if trip is not None and release_ms is None:
            size = round(.020/dt)
            if k+1>=size:
                mean = forces[k+1-size:k+1].mean(0)
                if np.linalg.norm(mean,axis=1).max() > trip:
                    pair.set(m,d,(False,False))
                    release_ms = 1000*dt*(k+1)
        if trip is not None and k+1==round(.2/dt):
            state.qpos[:] = d.qpos
            state.qvel[:] = d.qvel
            mj.mj_forward(m,state)
            descent = initial_z - state.subtree_com[0,2]
    assert root_error < 1e-5, root_error
    assert np.isfinite(forces).all() and not d.warning.number.any()
    if trip is not None:
        return dict(bend_deg=bend,speed_m_s=speed,step_ms=dt*1000,span_m=span,
                    threshold_N=trip,opening_ms=release_ms,descent200_m=descent)
    # First 100 ms, and maximum 20 ms moving average of the force vector in that interval.
    n = round(.10/dt)
    win = round(.02/dt)
    sums = np.concatenate([np.zeros((1,2,3)),np.cumsum(forces[:n],axis=0)])
    avg = (sums[win:]-sums[:-win])/win
    half = round(.50/dt)
    whole = np.concatenate([np.zeros((1,2,3)),np.cumsum(forces[:half],axis=0)])
    averages = (whole[win:]-whole[:-win])/win
    # Positive upward. Independent impulse balance over the moving whole model.
    expected = mass * (vz100 + speed - .1*m.opt.gravity[2])
    momentum_error = sums[-1,:,2].sum()*dt - expected
    mag = lambda u: np.linalg.norm(u,axis=-1)
    steady = forces[round(2./dt):,:,2].mean(0) if speed==0 else [None,None]
    rows = []
    for j in np.flatnonzero(mask):
        t = mag(forces[:n,j]).argmax()
        sat = np.max(np.abs(motors[:n,j])/limits[j],axis=0)
        rows.append(dict(hands=active,side=SIDES[j],bend_deg=bend,speed_m_s=speed,step_ms=dt*1e3,
            timeconst_ms=tau*1e3,mass_kg=mass,gap_mm=gap[j]*1e3,span_m=span,steady_z_N=steady[j],
            peak_N=mag(forces[t,j]),peak_ms=t*dt*1e3,max20_N=mag(avg[:,j]).max(),
            impulse100_Ns=mag(sums[-1,j])*dt,vertical100_Ns=sums[-1,j,2]*dt,
            moment_Nm=mag(moments[:n,j]).max(),residual_mm=stretch[:n,j].max()*1000,
            shoulder_elbow_fraction=sat[:4].max(),wrist_fraction=sat[4:].max(),
            direct_N=external[:n].max(),other_N=other.max(),balance_N=root_error,
            vz100_m_s=vz100,impulse_error_Ns=momentum_error,
            peak500_N=mag(forces[:half,j]).max(),peak500_ms=mag(forces[:half,j]).argmax()*dt*1e3,
            max20_in500_N=mag(averages[:,j]).max(),direct500_N=external[:half].max()))
        if dt==.005 and tau==.01 and active=='lr' and bend==0:
            for k in range(n):
                trace.append(dict(speed_m_s=speed,side=SIDES[j],t_ms=k*dt*1e3,fx=forces[k,j,0],fy=forces[k,j,1],
                                  fz=forces[k,j,2],force_N=mag(forces[k,j])))
    return rows


def catches(args):
    release = svm.Release(str(args.assets))
    rows,trace = [],[]
    for pose in poses(release):
        for dt in (.005,.0025,.00125):
            w = make_world(release,pose[-1],dt)
            for tau in (.01,.02,.04):
                for active in ('lr','l','r'):
                    for v in (0.,.5,1.,2.):
                        rows.extend(trial(w,pose,active,v,tau,trace))
        print('elbow setting',pose[0],len(rows),'hand records',flush=True)
    dump(args.out,'bar.csv',rows)
    dump(args.out,'trace.csv',trace)
    # Vary arm spacing independently of the contact solver in the straight-arm catch.
    width = []
    for roll in (.56,.64,.72):
        pose = next(poses(release,roll))
        w = make_world(release,pose[-1],.005)
        for speed in (0.,1.,2.):
            for row in trial(w,pose,'lr',speed,.01,[]):
                width.append(dict(roll_rad=roll,**row))
    dump(args.out,'width.csv',width)
    fixed = []
    for pose in poses(release,span=.30):
        w = make_world(release,pose[-1],.005)
        for speed in (0.,1.,2.):
            for row in trial(w,pose,'lr',speed,.01,[]):
                assert abs(row['span_m']-.30)<1.e-6
                fixed.append(row)
    dump(args.out,'fixed.csv',fixed)
    # A hypothetical overload release. This is a model of a switch, not a material rating.
    trips = []
    for pose in poses(release,span=.30):
        for dt in (.005,.00125):
            w = make_world(release,pose[-1],dt)
            for v in (0.,1.,2.):
                for force in (200,500,1000,2000):
                    trips.append(trial(w,pose,'lr',v,.01,[],trip=force))
    dump(args.out,'release.csv',trips)
def refinement(args):
    """Short fixed-control integration around the largest recorded collision."""
    label = 'g22_wander_vs_rules_seed921449'
    f = ROOT / 'records' / 'exam' / 'wander' / (label+'.result.json')
    state_type = mj.mjtState.mjSTATE_INTEGRATION
    cache, controls = {}, []
    step1 = mj.mj_step1
    # Re-enter on a control boundary, two steps before the collision. The CPU
    # policy continues to act on the original trajectory, once every 20 ms.
    def capture(m,d):
        k = round(d.time/.005)
        if k == 3940:
            z = np.empty(mj.mj_stateSize(m,state_type))
            mj.mj_getState(m,d,z,state_type)
            cache.update(model=m,state=z)
        if 3940 <= k < 3956:
            controls.append(d.ctrl.copy())
        step1(m,d)

    mj.mj_step1 = capture
    try:
        game,events = replay((f,str(args.assets)))
    finally:
        mj.mj_step1 = step1
    assert len(controls)==16
    m = cache['model']
    out = []
    for halves in (1,2,4):
        m.opt.timestep = .005/halves
        d = mj.MjData(m)
        mj.mj_setState(m,d,cache['state'],state_type)
        rows = ContactMeter()
        for k,u in enumerate(controls):
            d.ctrl[:] = u
            for _ in range(halves):
                mj.mj_step1(m,d)
                mj.mj_step2(m,d)
                rows.sample(m,d)
            if k%4==3:
                mj.mj_forward(m,d)
        hits = rows.episodes('wander',label,.08)
        hits = [e for e in hits if e['role']=='chaser' and e['side']=='left' and e['geom']=='ltb_top']
        assert hits
        hit = max(hits,key=lambda r:r['peak_N'])
        if halves==1:
            assert abs(game['arena_peak_N']-hit['peak_N']) < 1.e-6
        out.append(dict(dt_ms=5/halves,start_s=19.7+hit['start_s'],duration_ms=hit['steps']*5/halves,
                        events=len(hits),peak_N=hit['peak_N'],impulse_Ns=hit['impulse_Ns'],moment_Nm=hit['moment_Nm']))
    dump(args.out,'refinement.csv',out)
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, default=svm.ASSETS)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--smoke', action='store_true', help='replay one game per exam')
    p.add_argument('--mode', choices=['matches','bar','refine','both'], default='both')
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode in ('matches','both'):
        matches(args)
    if args.mode in ('refine','both'):
        refinement(args)
    if args.mode in ('bar','both'):
        catches(args)


if __name__ == '__main__':
    main()
