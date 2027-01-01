"""Image-plane extent and local deformation at the film exposures."""
import json
from pathlib import Path
import sys
import numpy as np
from foam_solid import surface


def measure(folder,verify=False):
    mesh=np.load(folder/'shape.npz')
    xyz=mesh['vertices'].astype(float)
    rest=mesh['reference'].astype(float)
    diag=mesh['diag']
    q,faces,_=surface()
    assert np.array_equal(mesh['faces'],faces)
    cam=np.load(folder/'pose.npz')
    with np.load(folder/'take.npz') as take:
        assert np.array_equal(take['indices'],mesh['indices'])
        body=take['objects'][:,-1]
    origin=body[:,:3]
    rot=body[:,3:].reshape(-1,3,3)
    world=xyz@rot.transpose(0,2,1)+origin[:,None]
    rays=(world-cam['C'][:,None])@cam['R'].transpose(0,2,1)@cam['K'].T
    assert rays[:,:,2].min()>0
    px=np.ptp(rays[:,:,:2]/rays[:,:,2:],axis=1)

    # Measure a material span on the underside near the free end. The
    # sagitta is independent of the sponge's rigid pose and roll.
    def index(x):
        d=np.linalg.norm(q-[x,-5./6.,-1.],axis=1)
        assert d.min()<1e-7
        return d.argmin()
    left,mid,right=map(index,(-.5,0.,.5))
    def lift(p):
        return 1000*(p[...,mid,2]-.5*(p[...,left,2]+p[...,right,2]))
    crease=lift(xyz)-lift(rest)
    # A separate pair of material points measures the axial compression
    # of the loaded side away from the underside crease.
    sides=[]
    for x in (-.5,.5):
        ids=[np.linalg.norm(q-[x,0.,z],axis=1).argmin() for z in (1.,-1.)]
        sides.append(1000*((rest[ids[0],2]-rest[ids[1],2])-
                       (xyz[:,ids[0],2]-xyz[:,ids[1],2])))
    compression=np.mean(sides,axis=0)
    records=[]
    for k in [30,89,91,134,293,318,337]:
        records.append(dict(frame=k,normal_N=round(diag[k,2],2),span_px=px[k].round(1).tolist(),
            span_mm=diag[k,-3:].round(2).tolist(),local_compression_mm=round(compression[k],2),
            underside_fold_mm=round(crease[k],2)))
    measures=dict(plate_diameter_mm=180,rest_span_mm=(1000*np.ptp(rest,axis=0)).round(2).tolist(),
        projection='Vertex envelope at exposure centre in the 1080 x 1920 fitted camera, before hand occlusion and shutter blur',
        compression='Decrease in mean local thickness at two midlength points halfway from centre to either side',
        fold='Change in underside midline height relative to two flanking points near the free end',
        peak_local_compression_mm=round(compression.max(),2),
        peak_fold_mm=round(crease.max(),2),samples=records)
    path=folder/'foam_measures.json'
    if verify:
        assert json.loads(path.read_text())==measures
    else:
        print(json.dumps(measures))
        path.write_text(json.dumps(measures,indent=2))
    return compression,crease


if __name__=='__main__':
    measure(Path(sys.argv[1]))
