"""Inspect the actual load path, support history and signed motion at the disputed frames."""
from full_record import *
import csv
def inspect(path):
    raw=np.load(path/'state.npz')
    q=raw['q'];p=q[:,69:-7].reshape(len(q),COUNT_PLATES,7)
    h=p[:,:,2];times=raw['markers']
    data=np.load(path/'contacts.npz');loads=data['supports'];dish=data['dish'];hand=data['hand']
    report=json.loads((path/'audit.json').read_text())
    replay=json.loads((path/'replay.json').read_text())
    plate=report['plates'];results=[]
    assert not replay['uncommanded_force_max']
    assert replay['motors']==69 and len(replay['free_mass'])==COUNT_PLATES+1
    assert p.shape[1]==COUNT_PLATES
    m=station_model()
    geom=[m.geom(i).name for i in range(m.ngeom)]
    assert not any(s.startswith(('lift','guide','pedestal')) for s in geom)
    floor=m.geom('sink_floor')
    assert m.geom_bodyid[floor.id]==0
    floor_z=floor.pos[2]+floor.size[2]
    assert abs(floor_z-(TOPZ-COUNT_PLATES*PITCH+H))<1.e-7
    for j,a in enumerate(plate):
        s,t=times[j+1:j+3]
        nxt=h[s:t+1,j+1]
        before=loads[s-80:s,j].mean()
        inactive=np.max(h[:s,j]-h[0,j])
        z=dish[s:t,j];leaves=np.flatnonzero((z[:,2]>.1)&(z[:,3]>.1)&(z[:,0]-z[:,1]<1.e-6)&(h[s:t,j]>h[s,j]+.003))
        d=dict(plate=j+1,frame_start=(s-ORIGIN)/STRIDE,top_at_start_mm=h[s,j]*1000,below_at_end_mm=nxt[-1]*1000,
                stack_drop_mm=1000*(h[s,j]-nxt[-1]),max_rise_of_next_mm=1000*(max(nxt)-nxt[0]),
                pre_action_max_rise_mm=inactive*1000,support_before_N=before,
                supported_by_left_hand_alone_ms=len(leaves)*DT*1000,
                direct_both_hands_ms=a['both_hands_simultaneous_ms'],peak_contact_other_N=a['direct_hits_N'])
        results.append(d)
    with (path/'stack.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    cam=np.load(path/'pose.npz')
    uv=np.load(path/'pixels.npz')['centers']
    m1=times[-1]
    def uvproj(k,point):
        out=cam['K']@cam['R'][k]@(np.array(point)-cam['C'][k])
        return out[:2]/out[2]
    ratios=[]
    for frame,ref in [(18,155),(293,48),(349,None)]:
        index=ORIGIN+frame*STRIDE
        x=p[index,:,:3]
        idx=np.flatnonzero((np.linalg.norm(x[:,:2]-AT[:2],axis=1)<.041)&(np.abs(x[:,2]-(TOPZ-np.arange(COUNT_PLATES)*PITCH))<.006))
        j=int(idx[np.argmax(x[idx,2])])
        center=uv[frame,j]
        front=np.array([uvproj(frame,m.geom(k).pos+np.array([0,0,m.geom(k).size[1]])) for k in ['extra0','extra1']])
        ratios.append(dict(frame=frame,reference_px=ref,estimated_gap_px=front[:,1].mean()-center[1],
                           working_plate=j+1,working_center=center,front_centers=front))
    review=[]
    for j,left,right,x,y in [(17,259,264,656,714),(18,298,301,625,459)]:
        a,b=uv[[left,right],j,0]
        review.append(dict(plate=j+1,frames=[left,right],reference_dx_px=y-x,simulation_dx_px=b-a,same_direction=bool((b-a)*(y-x)>0)))
    around=ORIGIN+91*STRIDE
    slide=dish[around-30:around+30,:,5].sum(axis=1)
    result=dict(plates_at_start=COUNT_PLATES,remaining=RESERVE,static_floor_mm=1000*floor_z,floor_support_pct=100*np.mean(loads[times[1]:,-1]>.05),
        bottom_peak_to_peak_mm=np.ptp(h[times[1]:,-1])*1000,base_contact_min_start_N=loads[times[1]-80:times[1]].mean(0).min(),
        total_drop_mm=(h[times[1],0]-h[-1,DISHES])*1000,previously_unhandled_max_ascent_mm=max(x['pre_action_max_rise_mm'] for x in results),
        reserve_max_drift_mm=1000*np.max(np.linalg.norm(p[:,DISHES:,:2]-AT[:2],axis=2)),
        lowest_pre_stroke_support_N=min(x['support_before_N'] for x in results),
        min_step_mm=min(x['stack_drop_mm'] for x in results),max_step_mm=max(x['stack_drop_mm'] for x in results),
        min_grip_ms=min(x['supported_by_left_hand_alone_ms'] for x in results),
        max_following_plate_rise_mm=max(x['max_rise_of_next_mm'] for x in results),held_sponge_slide_at_91_N=slide.mean(),
        screen=ratios,throws=review)
    (path/'stack.json').write_text(pack(result))
    print(pack(result))
    assert report['landed']==report['pinched_and_lifted']==report['sliding']==DISHES
    assert result['min_grip_ms']>0 and result['min_step_mm']>0
    assert result['lowest_pre_stroke_support_N']>.05
    assert result['bottom_peak_to_peak_mm']<.5 and result['reserve_max_drift_mm']<20
if __name__=='__main__':inspect(Path(sys.argv[1]))
