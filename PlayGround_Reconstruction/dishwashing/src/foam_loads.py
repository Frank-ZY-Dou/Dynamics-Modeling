"""Solve the original contact problem and sample tractions in the free sponge frame."""
from full_station import station_model, mj
from pathlib import Path
import json,sys
import numpy as np

def extract(t):
    raw=np.load(t/'state.npz')
    q,v,cmd=raw['q'],raw['v'],raw['control']
    m=station_model()
    sponge=m.body('sponge').id
    me=m.geom_bodyid==sponge
    assert m.nbody and np.sum(me)==91 and m.nu==69 and np.sum(m.jnt_bodyid==sponge)==1
    assert m.jnt_type[-1]==mj.mjtJoint.mjJNT_FREE
    d=mj.MjData(m)
    d.qpos[:]=q[0];d.qvel[:]=v[0]
    mj.mj_forward(m,d)
    typ=m.geom_contype&127
    # Grip features and the 84 compliant contact spheres belong to one free body.
    ids=np.array([int(m.geom(j).name.split('_')[-1]) if m.geom(j).name.startswith('scrub_') else -1 for j in range(m.ngeom)])
    out=[];step=[]; fingerforce=[];plateforce=[];bad=0.;err=0.
    for i,u in enumerate(cmd):
        d.ctrl[:]=u
        mj.mj_step(m,d)
        err=max(err,np.max(np.abs(d.qpos-q[i+1])),np.max(np.abs(d.qvel-v[i+1])))
        bad=max(bad,np.max(np.abs(d.qfrc_actuator[69:])),np.max(np.abs(d.xfrc_applied)),np.max(np.abs(d.qfrc_applied)))
        g=d.contact.geom
        rows=np.flatnonzero(me[g].any(axis=1)&(d.contact.efc_address>=0))
        if not len(rows):
            fingerforce.append(0.);plateforce.append(0.);continue
        a,b=g[rows].T
        hand_first=me[b]
        mine=np.where(hand_first,b,a)
        other=np.where(hand_first,a,b)
        side=np.where(hand_first,1.,-1.)
        adr=d.contact.efc_address[rows]
        p=d.efc_force[adr[:,None]+np.arange(3)]
        fingerforce.append(p[typ[other]==8,0].sum())
        plateforce.append(p[typ[other]==2,0].sum())
        R=d.xmat[sponge].reshape(3,3)
        frame=d.contact.frame[rows].reshape(-1,3,3)@R
        normal=frame[:,0,:]*side[:,None]
        vec=np.einsum('ni,nij->nj',p,frame)*side[:,None]
        dist=d.contact.dist[rows]
        xyz=(d.contact.pos[rows]-d.xpos[sponge])@R-normal*dist[:,None]*.5
        if i%6==0:
            out.append(np.column_stack([np.full(len(rows),i),typ[other],other,ids[mine],p[:,0],dist*1000,xyz*1000,normal,vec]))
        if not i%4500:print('motor replay',i,'max error',err,flush=True)
    saved=np.load(t/'contacts.npz')
    max_fdiff=max(np.abs(np.array(fingerforce)-saved['hand'][:,2]).max(),np.abs(np.array(plateforce)-saved['dish'][:,:,4].sum(1)).max())
    assert err<1e-10 and bad==0 and max_fdiff<1.e-8,(err,bad,max_fdiff)
    arr=np.vstack(out)
    np.savez_compressed(t/'tractions.npz',rows=arr,names=[m.geom(j).name for j in range(m.ngeom)])
    summary=dict(solver_steps=len(cmd),sample_hz=300,contacts=len(arr),sponge_free_joints=1,pressure_sites=int((ids>=0).sum()),
                 max_motion_error=float(err),prop_actuation=float(bad),force_difference_N=float(max_fdiff))
    print(summary)
    (t/'traction_check.json').write_text(json.dumps(summary,indent=2))
    for label,f in [('grip',fingerforce),('plate',plateforce)]:
        print(label,'N',np.percentile(f,[0,25,50,85,99,100]).round(3))
    np.set_printoptions(precision=2,suppress=True)
    for g in np.unique(arr[:,2]).astype(int):
        r=arr[(arr[:,2]==g)&(arr[:,4]>.02)]
        if not len(r):continue
        if m.geom(g).name.startswith('face') and m.geom(g).name!='face0':continue
        print(m.geom(g).name,len(r),'xyz',np.average(r[:,6:9],axis=0,weights=r[:,4]),'n',np.average(r[:,9:12],axis=0,weights=r[:,4]),'peak',round(r[:,4].max(),2))
    for typ0 in (2,8,1):
        r=arr[(arr[:,1]==typ0)&(arr[:,4]>.006)]
        if len(r):print('positions, penetration',typ0,np.percentile(r[:,[6,7,8,5]],(0,5,50,95,100),axis=0))
if __name__=='__main__':extract(Path(sys.argv[1]))
