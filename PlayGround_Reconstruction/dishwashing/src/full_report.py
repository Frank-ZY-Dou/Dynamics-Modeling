"""Build an audit table and export joint, free body and calibrated camera transforms for rendering."""
from full_record import *
from full_clean import map_strokes,GRID
from contact_measure import orient,mesh_export,get_intervals
from scipy.ndimage import maximum_filter
import csv
def conservative(hit):
    # Reapply the earlier 4 mm footprint convention to detected sliding samples.
    U=np.linspace(-.09,.09,96)
    rad=np.hypot(U[:,None],U[None,:])
    a=np.zeros((96,96),'u1')
    uv=np.rint((hit[:,1:3]+.09)/.18*95).astype(int).clip(0,95)
    a[uv[:,1],uv[:,0]]=1
    r=np.arange(-2,3)
    strip=maximum_filter(a,footprint=(r[:,None]**2+r[None,:]**2)<=4)
    return 100*strip[rad<=.060].mean(),100*strip[rad<=.090].mean()
def screen(cam,pts):
    rel=np.einsum('fij,fkj->fki',cam['R'],pts-cam['C'][:,None,:])
    pix=rel@cam['K'].T
    return pix[:,:,:2]/pix[:,:,2:]
def render_log(path,m,q,frames,turns,film):
    ids=np.flatnonzero((m.geom_group==2)&(m.geom_type==mj.mjtGeom.mjGEOM_MESH))
    assert len(ids)==87+(2 if CLIP else 0)
    d=mj.MjData(m)
    mesh_export(m,ids,path)
    bot=[];pose=[]
    bodies=[m.body(f'plate{i}').id for i in range(COUNT_PLATES)]+[m.body('sponge').id]
    # FK on a separate display model. Never feed any of these poses back into the solver.
    for i in frames:
        d.qpos[:]=q[i];mj.mj_forward(m,d)
        bot.append(np.c_[d.geom_xpos[ids],d.geom_xmat[ids]])
        pose.append(np.c_[d.xpos[bodies],d.xmat[bodies]])
    from full_station import PITCH,H,TOPZ
    np.savez(path/'take.npz',robot=bot,objects=pose,turns=turns,fps=FPS,stain=film,indices=frames,
          floor=TOPZ-COUNT_PLATES*PITCH+H,pitch=PITCH,h=H,foot=FOOT_R,tub=TUB,front=FRONT_LEFT,ledge=LEDGE)
    local=path/'pose.npz'
    cam=np.load(local)
    assert cam['C'].shape==(COUNT,3) and cam['R'].shape==(COUNT,3,3)
    uv=screen(dict(R=cam['R'][:len(frames)],C=cam['C'][:len(frames)],K=cam['K']),np.array(pose)[:,:,:3])
    np.savez(path/'pixels.npz',centers=uv)
    from marks import pad_marks
    error=np.linalg.norm(uv[:,-1]-pad_marks[:len(uv)],axis=1)
    return dict(median_sponge_error_px=np.median(error),mean_sponge_error_px=error.mean(),
                frame_width=1080,frame_height=1920,calibration='pose13')
def audit(path,write=True):
    m=station_model()
    with np.load(path/'state.npz') as raw:
        q=raw['q'];v=raw['v'];U=raw['control'];markers=raw['markers']
    log=np.load(path/'contacts.npz')
    dish=log['dish'];hand=log['hand']
    N=len(dish);t=np.arange(N)
    frames=np.arange(ORIGIN,N,STRIDE)
    assert len(frames)==COUNT
    film=np.empty((COUNT,COUNT_PLATES,GRID,GRID),'u1')
    results=[];toss=[];doses=[]
    for j in range(DISHES):
        z=dish[:,j]
        s=69+7*j
        ctr=q[:,s:s+3];R=orient(q[:,s+3:s+7])
        com=ctr+R@m.body(f'plate{j}').ipos
        x=ctr[-1]
        start,end=markers[j+1:j+3]
        end=min(end,start+round(.56/DT))
        pinch=(z[:,2]>.10)&(z[:,3]>.10)
        lifted=pinch&((z[:,0]-z[:,1])<1.e-6)&(ctr[:-1,2]>ctr[start,2]+.003)
        active=(t>=start)&(t<end)
        last=np.flatnonzero(active&(z[:,1]>1.e-6))
        rel=int(last[-1]+1) if len(last) else int(end)
        span,a,b=max(((b-a,a,b) for a,b in get_intervals((t>=rel)&(t<rel+round(.46/DT))&(z[:,0]<1.e-6))),default=(0,rel,rel))
        if span>=5:
            # Fit initial velocity, never the acceleration. Measure deviation from unforced gravity.
            tau=(np.arange(a,b+1)-a)*DT
            delta=com[a:b+1]-com[a] + .5*tau[:,None]**2*np.array([0.,0.,9.81])
            vfit=tau@delta/(tau@tau)
            resid=np.linalg.norm(delta-tau[:,None]*vfit,axis=1).max()*1000
        else:resid=None
        slide=(z[:,5]>.10)
        speed=z[:,6]/np.maximum(1.e-9,z[:,5])
        peak=int(start+ctr[start:end,2].argmax())
        nz=R[start:end,2,2]
        impact=int(np.flatnonzero((t>=rel)&(ctr[:-1,1]>.182)&(z[:,0]>.04))[0]) if np.any((t>=rel)&(ctr[:-1,1]>.182)&(z[:,0]>.04)) else N
        hit=log['spots%d'%j]
        stats,film[:,j],dose=map_strokes(hit,total=COUNT,origin=ORIGIN)
        doses.append(dose)
        area60,area90=conservative(hit)
        hz=(peak-ORIGIN)/STRIDE
        toss.append((rel-ORIGIN)/STRIDE)
        rear=bool(.139<=x[0]<=.597 and .182<=x[1]<=.451 and x[2]>=TUB-.012 and x[2]<.85)
        # Simultaneous left opposing forces and independent right sponge contacts.
        botharm=slide&(hand[:,0]>.06)&(hand[:,1]>.06)
        rec=dict(index=j+1,opposed_ms=1000*DT*sum(pinch&active),unsupported_pinch_ms=1000*DT*sum(lifted&active),
            left_fingers_max_N=max(z[:,1]),slide_ms=1000*DT*sum(slide),slide_while_gripped_ms=1000*DT*sum(botharm),both_hands_simultaneous_ms=1000*DT*sum(botharm&pinch&active),
            pressure_weighted_slide_mm=1000*DT*speed[slide].sum(),peak_scrub_N=z[:,5].max(),**stats,
            area60_fixed4mm_pct=area60,area90_fixed4mm_pct=area90,
            release_frame=toss[-1],reference_turn_frame=turns[j],peak_frame=hz,peak_delta_frames=hz-turns[j],
            peak_rise_mm=(ctr[peak,2]-ctr[start,2])*1000,turn_deg=np.degrees(np.arccos(np.clip(nz.min(),-1,1))),
            max_air_ms=span*1000*DT,freefall_residual_mm=resid,air_from_step=a,air_to_step=b,
            impact_x_m=ctr[impact,0],impact_y_m=ctr[impact,1],impact_z_m=ctr[impact,2],impact_frame=(impact-ORIGIN)/STRIDE,
            final_x_m=x[0],final_y_m=x[1],final_z_m=x[2],final_speed_mps=np.linalg.norm(v[-1,69+6*j:72+6*j]),
            final_nz=R[-1,2,2],in_receiver=rear,
            direct_hits_N=max(z[:,7]),left_contact_after_end_N=z[end:,1].max(initial=0.))
        print('plate',j+1,*(round(float(rec[k]),2) for k in ['opposed_ms','unsupported_pinch_ms','max_air_ms','peak_rise_mm','peak_delta_frames','turn_deg','center_area','estimated_removal','final_y_m']),rear,flush=True)
        results.append(rec)
    for j in range(DISHES,COUNT_PLATES):
        _,film[:,j],_=map_strokes(log['spots%d'%j],total=COUNT,origin=ORIGIN)
    from full_rinse import rinse
    rinsed=rinse(q,DT,results,ORIGIN,STRIDE,film,doses)
    with open(path/'plates.csv','w',newline='') as a:
        writer=csv.DictWriter(a,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    def col(k):return np.array([a[k] for a in results])
    window=(np.arange(N)>=ORIGIN)
    opposed=(hand[:,0]>.06)&(hand[:,1]>.06)
    full=dict(rinse=rinsed,frames=len(frames),fps=FPS,seconds=COUNT/FPS,preroll_s=ORIGIN*DT,
              dishes=DISHES,landed=col('in_receiver').sum(),flipped_beyond_90=(col('turn_deg')>90).sum(),
              pinched_and_lifted=(col('unsupported_pinch_ms')>0).sum(),sliding=(col('slide_while_gripped_ms')>0).sum(),
              mean_area_center_pct=col('center_area').mean(),mean_area_full_pct=col('full_area').mean(),
              mean_4mm_center_pct=col('area60_fixed4mm_pct').mean(),mean_clean_pct=col('estimated_removal').mean(),
              min_clean_pct=col('estimated_removal').min(),max_clean_pct=col('estimated_removal').max(),
              right_opposed_pct=100*opposed[window].mean(),max_sponge_shift_mm=1000*np.linalg.norm(hand[:,3:6],axis=1).max(),
              peak_MAE_frames=np.abs(col('peak_delta_frames')).mean(),peak_max_err_frames=np.abs(col('peak_delta_frames')).max(),
              max_depth_mm=log['depth'].max(axis=0)*1000,hand_impact_peaks_N=hand[:,6:].max(axis=0),
              actuator_peaks_Nm=abs(U[:,:69]).max(axis=0),stack_reserve=RESERVE,
              max_arm_rad_s=abs(v[:,np.r_[15:22,42:49]]).max(),plates=results)
    if write:full['camera']=render_log(path,m,q,frames,toss,film)
    (path/'audit.json').write_text(pack(full))
    print('summary',pack({k:v for k,v in full.items() if k not in ('plates','actuator_peaks_Nm')}),flush=True)
    return full
if __name__=='__main__':audit(Path(sys.argv[1]))
