"""Export meshes and convert free-body rotations for rendering."""
import numpy as np
from scipy.spatial.transform import Rotation
def mesh_export(m,ids,folder):
    blob={}; names=[]
    for j,g in enumerate(ids):
        i=m.geom_dataid[g]
        names.append(m.mesh(i).name)
        blob[f'v{j}']=m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i]+m.mesh_vertnum[i]]
        blob[f'f{j}']=m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i]+m.mesh_facenum[i]]
    np.savez(folder/'meshes.npz',names=names,**blob)
def orient(q):return Rotation.from_quat(np.roll(q,-1,axis=1)).as_matrix()
def get_intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
