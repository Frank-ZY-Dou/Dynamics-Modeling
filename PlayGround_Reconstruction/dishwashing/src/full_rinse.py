"""One-way water impingement and surface rinse. No write access to solver state."""
from full_clean import GRID,UV,du,rd,disk,texture
from full_station import H,PITCH,FOOT_R
from full_water import TAP,V,G
import numpy as np
from flow_crossings import first
import json
from pathlib import Path
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
# Sample a constant flow rate given by the simulated nozzle area and launch speed.
rate=np.pi*.0065**2*np.linalg.norm(V)
sub=6
def rinse(q,dt,marks,start,stride,film,doses):
    """Integrate incident volume. Treat loosely attached residue separately from the scrub dose."""
    take=np.arange(0,len(q)-1,sub)
    nt=len(take)
    z=q[take,69:].reshape(nt,-1,7)
    poses=z[:,:,:3]
    rotations=Rotation.from_quat(np.roll(z[:,:,3:].reshape(-1,4),-1,axis=1)).as_matrix().reshape(nt,-1,3,3)
    t=np.arange(nt);N=poses.shape[1]-1
    sample=dt*sub
    frames=len(film)
    rng=np.random.default_rng(925)
    spread=np.zeros((frames,N,GRID,GRID),np.float32)
    through=np.zeros((nt,N),float)
    # Parcels retain their identity from exit until they first touch a face, underside, or sponge.
    P=8
    xyz=np.zeros((nt,P,3));speed=np.zeros_like(xyz)
    az=rng.uniform(0,2*np.pi,(nt,P))
    r=.0065*np.sqrt(rng.random((nt,P)))
    xyz[:]=TAP
    xyz[:,:,0]+=r*np.cos(az);xyz[:,:,1]+=r*np.sin(az)
    speed[:]=V;speed+=rng.normal(0.,.012,xyz.shape)
    dv=np.array([0.,0.,-G*sample])
    vol=rate*sample/P
    idx=np.repeat(t,P);p=xyz.reshape(-1,3);u=speed.reshape(-1,3)
    # Charge each parcel only to its first collision. A face, its underside, the
    # bearing ring and the padded sponge all block water. Only the top receives a dose.
    blocked_by_sponge=back_hits=skipped=count=0
    # Common random numbers for paired motor tests. Allocate a repeatable
    # stream of spray directions to each segment. Counts do not determine
    # collisions, deposited volume, or the trajectory of any free body.
    record=Path(__file__).with_name('water_draws.json')
    budgets=json.loads(record.read_text()) if record.exists() else []
    for k in range(100):
        if not len(p):break
        active=(idx+1<nt)&(p[:,2]>.49)
        idx=idx[active];p=p[active];u=u[active]
        if not len(idx):break
        end=p+sample*(u+.5*dv)
        f,owner,upper,point,delta=first(p,end,idx,poses,rotations,H,PITCH,FOOT_R)
        sel=np.flatnonzero(upper)
        blocked_by_sponge+=int((owner==N).sum())
        back_hits+=int(((owner>=0)&(owner<N)&~upper).sum())
        ndraw=budgets[k] if k<len(budgets) else len(sel)
        direction_draws=rng.uniform(0.,2*np.pi,ndraw)
        if ndraw<len(sel):
            direction_draws=np.r_[direction_draws,np.random.default_rng(17928+k).uniform(0.,2*np.pi,len(sel)-ndraw)]
        if len(sel):
            dish=owner[sel]
            ti=idx[sel]
            np.add.at(through,(ti,dish),vol)
            count+=len(sel)
            skipped+=int(np.count_nonzero(H+(1.-f[sel])*delta[sel,2]<-H-.0008))
            uv0=point[sel,:2]
            locvel=delta[sel]/sample
            azimuth=direction_draws[:len(sel)]
            direction=np.c_[np.cos(azimuth),np.sin(azimuth)]
            v0=.44*locvel[:,:2]+direction*np.abs(locvel[:,2:])*.54
            grav=-G*rotations[ti,dish,2,:2]
            tau=.050
            for elapsed,share in ((.0,.23),(.017,.23),(.035,.21),(.06,.19),(.09,.14)):
                s=tau*(1.-np.exp(-elapsed/tau))
                moved=uv0+v0*s+tau*grav*(elapsed-s)
                frame=np.ceil((take[ti]+sub*f[sel]+elapsed/dt-start)/stride).astype(int)
                valid=(np.linalg.norm(moved,axis=1)<.090)&(frame<frames)
                uv=np.rint((moved[valid]-UV[0])/du).astype(int).clip(0,GRID-1)
                at=np.maximum(0,frame[valid])
                np.add.at(spread,(at,dish[valid],uv[:,1],uv[:,0]),vol*share)
        keep=owner<0
        p=end[keep];u=u[keep]+dv;idx=idx[keep]+1
    assert count+back_hits+blocked_by_sponge<=P*nt
    assert abs(through.sum()-count*vol)<1e-10
    # A thin layer spreads over a wet plate at impact. Unexposed pixels receive no rinse.
    # At most half the local soil is assumed soluble, the rest requires sponge work.
    # 1 mm is the assumed e-folding equivalent depth. This is a visual constitutive model.
    from full_clean import stress_texture
    old=stress_texture()
    start_soil=texture();base=start_soil.sum()
    assert film.shape[1]==N and len(marks)==len(doses)<=N
    reserve=[]
    for j in range(N):
        field=np.zeros((GRID,GRID),np.float32)
        for k in range(frames):
            d=spread[k,j]
            if d.any():
                field+=gaussian_filter(d,.010/du,mode='constant')/du**2
            if field.any():
                loss=(1.-np.exp(-field/.001))*.50
                film[k,j]=np.rint(film[k,j]*(1.-loss)).astype('u1')
        if j>=len(marks):
            reserve.append(dict(plate=j+1,incident_ml=1.e6*through[:,j].sum(),
                              rinse_footprint_pct=float(100*(field[disk]>.0001).mean()),
                              final_visual_residue_sum=int(film[-1,j].sum())))
            continue
        rec=marks[j]
        rec['tap_incident_ml']=1.e6*through[:,j].sum()
        rec['rinse_footprint_pct']=100*(field[disk]>.0001).mean()
        removed=1.-.5*(1.-np.exp(-field/.001))
        remaining=start_soil*np.exp(-doses[j]/12.)*removed
        scrub=np.exp(-doses[j]/12.)
        trace=start_soil*scrub
        rec.update(covered_soil_cells=int(np.sum((start_soil>0.)&(doses[j]>0.))),
                   initial_soil_cells=int(np.sum(start_soil>0.)),
                   max_scrub_only_residue_255=float(trace.max()*255),
                   visible_before_rinse=int(np.sum(trace*255>=.5)),
                   visible_after_rinse=int(np.sum(remaining*255>=.5)),
                   max_final_residue_255=float(remaining.max()*255),
                   old_pattern_scrub_only_pct=100*(1.-(old*scrub).sum()/old.sum()),
                   old_pattern_with_rinse_pct=100*(1.-(old*scrub*removed).sum()/old.sum()))
        rec['model_removal_with_rinse_pct']=100*(1.-remaining.sum()/base)
    return dict(jet_lpm=rate*60000.,incident_ml=1.e6*through.sum(),
                thrown_incident_ml=1.e6*through[:,:len(marks)].sum(),reserve=reserve,
                hits=count,passed_face_between_samples=skipped,underside_or_edge_hits=back_hits,
                intercepted_by_sponge=blocked_by_sponge,emitted=P*nt,mean_model_removal_with_rinse_pct=np.mean([e['model_removal_with_rinse_pct'] for e in marks]))
