"""Independent geometry and motion checks. No state from here enters the solver."""
from full_record import *
from full_match import XY
from full_clean import texture,stress_texture,application
import csv
def read(rows):
    with rows.open() as f:return list(csv.DictReader(f))
def intervals(bit):
    return np.flatnonzero(np.diff(np.r_[False,bit,False])).reshape(-1,2)
def velocity(rows,cols):
    xy=np.asarray([[float(r[c]) for c in cols] for r in rows])
    return np.diff(xy,axis=0)/np.diff([float(r['frame']) for r in rows])[:,None]
def velocity_stats(root):
    tracks=read(root/'tracks.csv')
    values=[];all_speed=[];all_pos=[]
    for j in range(19):
        rows=[r for r in tracks if int(r['plate'])==j+1]
        ref=velocity(rows,('ref_u','ref_v'))
        sim=velocity(rows,('sim_u','sim_v'))
        def meters(v):
            return np.linalg.norm(v,axis=1)
        a=meters(sim-ref)
        b=np.abs(meters(sim)-meters(ref))
        u=np.asarray([float(r['error_px']) for r in rows])
        all_speed.extend(np.c_[a,b,meters(ref),meters(sim)].tolist())
        all_pos.extend(u.tolist())
        values.append(dict(plate=j+1,samples=len(rows),mean_px=u.mean(),
            vector_diff_px_per_frame=a.mean(),speed_diff_px_per_frame=b.mean(),
            ref_px_per_frame=meters(ref).mean(),sim_px_per_frame=meters(sim).mean()))
    d=np.mean(all_speed,axis=0)
    return dict(marks=len(all_pos),mean_px=np.mean(all_pos),intervals=len(all_speed),vector_diff_px_per_frame=d[0],
        speed_diff_px_per_frame=d[1],ref_px_per_frame=d[2],sim_px_per_frame=d[3],per_plate=values)
def clearance(m,d,q,which,agents):
    d.qpos[:]=q
    mj.mj_kinematics(m,d)
    mj.mj_comPos(m,d)
    # Update only the pose of rigid collision surfaces using the official kinematics pipeline.
    mj.mj_fwdPosition(m,d)
    diff=d.geom_xpos[which,None]-d.geom_xpos[agents][None]
    near=np.linalg.norm(diff,axis=2)-m.geom_rbound[which,None]-m.geom_rbound[agents][None]<.0025
    out=.0025
    for a,b in zip(*np.nonzero(near)):
        dist=mj.mj_geomDistance(m,d,int(which[a]),int(agents[b]),.0025,None)
        out=min(out,dist)
        if out<=0.:return 0.
    return out
def verify(root):
    m=station_model();d=mj.MjData(m)
    audit=json.loads((root/'audit.json').read_text())
    sets=np.load(root/'contacts.npz')
    state=np.load(root/'state.npz')
    q=state['q'];v=state['v'];t=np.arange(len(v)-1)
    ids=groups(m)
    agents=np.flatnonzero(np.isin(ids.groups,[4,8,16,32]))
    times=state['markers']
    allforce=sets['dish'];touches=sets['touches'];uf=sets['agent_force']
    rows=[];failed=[]
    soil=texture()
    # Start at the first unsupported opposing grasp, not at the last hand contact.
    for j,row in enumerate(audit['plates']):
        first=times[j+1]
        z=allforce[:,j]
        lifted=(t>=first)&(z[:,2]>.10)&(z[:,3]>.10)&((z[:,0]-z[:,1])<1.e-6)&(q[:-1,71+7*j]>q[first,71+7*j]+.003)
        grip=int(np.flatnonzero(lifted)[0])
        air=intervals((touches[:,j]==0)&(t>=grip))
        side=np.flatnonzero(ids.plate==j)
        distances=[]
        for a,b in air:
            if b-a>=10:break
            far=max(clearance(m,d,q[i],side,agents) for i in range(a,b))
            distances.append([int(a),int(b-a),float(far*1.e3)])
        else:raise ValueError(j)
        release=int(a)
        seen=np.flatnonzero(touches[release:,j]!=0)+release
        # A 1 mm geometric gap while still in the fingers is separately counted even before 10 ticks.
        widest=max([k[2] for k in distances],default=0.)
        approx=int(round(row['release_frame']*STRIDE))+ORIGIN
        force=float(np.max(uf[release:,j],initial=0.))
        geomcount=lambda code:int(((touches[release:,j]&code)!=0).sum())
        take=sets[f'spots{j}'];dose=np.zeros_like(soil)
        for event in take:
            if event[0]>=release:break
            application(dose,DT,*event[1:])
        wet=soil*np.exp(-dose/12.)
        missing=int(np.sum((soil>0.)&(dose<=0.)))
        bins=int((wet*255>=.5).sum())
        speed=np.linalg.norm(v[release,69+6*j:72+6*j])
        rear=round(row['impact_frame']*STRIDE)+ORIGIN
        speed_in=np.linalg.norm(v[rear,69+6*j:72+6*j])
        largest=z[max(rear,0):min(rear+30,len(z)),0].max(initial=0.)
        ed=dict(plate=j+1,first_grip=grip,separated_step=release,
            separated_frame=(release-ORIGIN)/STRIDE,release_log_step=approx,small_gaps=len(distances),
            widest_grip_gap_mm=widest,longest_grip_gap_ms=max([a[1] for a in distances],default=0)*DT*1000,
            num_later_contacts=len(seen),left=geomcount(1),right=geomcount(2),sponge=geomcount(4),arm=geomcount(8),
            max_contact_after_release_N=force,first_later_step=int(seen[0]) if len(seen) else None,
            release_speed_m_s=float(speed),receiver_speed_m_s=float(speed_in),peak_rear_load_N=float(largest),
            initial_cells=int(np.sum(soil>0)),missed_cells=missing,visible_at_release=bins,
            max_residual_255_at_release=float(wet.max()*255),removed_before_rinse_pct=100*(1.-wet.sum()/soil.sum()),
            stress_before_rinse_pct=100*(1.-np.sum(stress_texture()*np.exp(-dose/12.))/stress_texture().sum()))
        rows.append(ed)
        if bins or missing or len(seen) or force or widest>=1. or not row['in_receiver']:failed.append(j+1)
        print('audit',j+1,'pre-release residual peak',round(wet.max()*255,4),'pre-release cells',missing,bins,'prior gap mm',round(widest,4),'return hits',len(seen),'after N',force,flush=True)
    vals=lambda k:np.array([p[k] for p in rows])
    with (root/'release.csv').open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    record=dict(rule='First ten continuous integration steps without geometric contact with either hand, either arm or the sponge after a supported pinch clears the stack. All shorter pre-release gaps are also checked for spatial clearance of 1 mm. No force threshold on later contact flags.',
        cells_per_dish=int(np.count_nonzero(soil)),missed_cells=int(sum(vals('missed_cells'))),
        visible_cells_at_release=int(sum(vals('visible_at_release'))),peak_at_release_255=vals('max_residual_255_at_release').max(),
        mean_before_rinse_pct=vals('removed_before_rinse_pct').mean(),worst_before_rinse_pct=vals('removed_before_rinse_pct').min(),
        mean_heavy_pct=np.mean([p['old_pattern_with_rinse_pct'] for p in audit['plates']]),
        lowest_heavy_pct=min(p['old_pattern_with_rinse_pct'] for p in audit['plates']),
        total_later_hits=int(sum(vals('num_later_contacts'))),later_peak_N=vals('max_contact_after_release_N').max(),
        largest_pre_release_gap_mm=vals('widest_grip_gap_mm').max(),peak_rear_load_N=vals('peak_rear_load_N').max(),
        served=19,exceptions=failed,marks=velocity_stats(root),plates=rows)
    (root/'release.json').write_text(pack(record))
    print('exceptions',failed)
    if failed:
        raise RuntimeError(f"Release or surface check failed for plates {failed}")
if __name__=='__main__':verify(*map(Path,sys.argv[1:]))
