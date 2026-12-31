"""Expose the first stroke at 300 Hz directly from the physics history, including the pre-roll."""
from full_record import *
from full_clean import map_strokes,GRID
from full_rinse import rinse
from full_water import render
from contact_measure import orient
import shutil

START=480
STEP=6
SIZE=180
HZ=300
def detail(root):
    folder=root/'first'
    folder.mkdir(exist_ok=True)
    # Every pose below is indexed by an original physics step.
    m=station_model()
    d=mj.MjData(m)
    state=np.load(root/'state.npz')
    q=state['q']
    order=START+STEP*np.arange(SIZE)
    raw=np.load(root/'contacts.npz')
    take=np.load(root/'take.npz')
    rows=[]
    robot=np.flatnonzero((m.geom_group==2)&(m.geom_type==mj.mjtGeom.mjGEOM_MESH))
    assert len(robot)==89 and abs(DT*STEP*HZ-1)<1e-9
    points=q[order,69:].reshape(SIZE,COUNT_PLATES+1,7)
    poses=np.concatenate([points[:,:,:3],orient(points[:,:,3:].reshape(-1,4)).reshape(SIZE,COUNT_PLATES+1,9)],axis=2)
    for k in order:
        d.qpos[:]=q[k];mj.mj_forward(m,d)
        rows.append(np.c_[d.geom_xpos[robot],d.geom_xmat[robot]])
    rows=np.stack(rows)
    both,s,t=np.intersect1d(order,take['indices'],return_indices=True)
    expected=take['indices'][(take['indices']>=order[0])&(take['indices']<=order[-1])]
    assert len(both)==10 and np.array_equal(both,expected) and np.max(abs(rows[s]-take['robot'][t]))<1.e-10
    assert np.max(abs(poses[s]-take['objects'][t]))<1.e-10
    # Integrate with the same parcel clock as the full film. Keep one extra sample past the last exposure.
    layers=np.empty((SIZE+1,COUNT_PLATES,GRID,GRID),'u1')
    doses=[]
    metrics=[]
    for j in range(DISHES):
        record,layers[:,j],dose=map_strokes(raw[f'spots{j}'],total=SIZE+1,fps=HZ,origin=START)
        metrics.append(record);doses.append(dose)
    for j in range(DISHES,COUNT_PLATES):
        _,layers[:,j],_=map_strokes(raw[f'spots{j}'],total=SIZE+1,fps=HZ,origin=START)
    rinse(q,DT,metrics,START,STEP,layers,doses)
    diff=abs(layers[s].astype(int)-take['stain'][t].astype(int))
    assert diff.max()<=1,diff.max()
    for name in ('meshes.npz','pose.npz'):shutil.copyfile(root/name,folder/name)
    np.savez(folder/'contacts.npz',dish=raw['dish'][:order[-1]+STEP])
    np.savez(folder/'state.npz',dt=DT)
    np.savez(folder/'take.npz',robot=rows,objects=poses,indices=order,fps=HZ,stain=layers[:-1],
             turns=(take['turns']*60+ORIGIN-START)/STEP,
             **{key:take[key] for key in ['floor','pitch','h','foot','tub','front','ledge']})
    plot=raw['dish'][order[0]:order[-1]+STEP,0].reshape(SIZE,STEP,8)
    pinch=np.minimum(plot[:,:,2],plot[:,:,3])
    no_support=(plot[:,:,0]-plot[:,:,1]<1.e-6)&(q[order[0]:order[-1]+STEP,71].reshape(SIZE,STEP)>TOPZ+.003)
    free=np.all(plot[:,:,0]<1.e-6,axis=1)
    release=round(json.loads((root/'audit.json').read_text())['plates'][0]['release_frame']*60+ORIGIN)
    flags=np.any((pinch>.10)&no_support,axis=1)
    press=plot[:,:,5].max(1)
    assert (flags.sum()>=6 and np.any(free&(order>=release)) and max(press)>.1)
    np.savez(folder/'trace.npz',steps=order,press=press,pinch=pinch.max(1),free=free,lift=flags,release=release)
    evidence=dict(solver_hz=1800,exposure_hz=HZ,video_hz=30,first_step=START,step_stride=STEP,frames=SIZE,
                 release_step=release,overlap_steps=both.tolist(),peak_overlap_residue_difference_8bit=int(diff.max()),
                 unsupported_pinch_bins=int(flags.sum()),contact_free_bins_after_release=int(sum(free&(order>=release))))
    print('Detail motion',evidence,flush=True)
    (root/'detail_check.json').write_text(json.dumps(evidence,indent=1))
    render(folder)
if __name__=='__main__':detail(Path(sys.argv[1]))
