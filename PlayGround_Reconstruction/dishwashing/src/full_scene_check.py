"""Evaluate the production Blender scene at every exposure, without rendering."""
import os,sys,json
from pathlib import Path
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view
source=Path(__file__).with_name('full_scene.py')
init,split,render_loop=source.read_text().rpartition('\nfor k in todo:\n')
assert split and 'bpy.ops.render.render' in render_loop and 'bpy.ops.render.render' not in init
scene=dict(__file__=str(source),__name__='__main__')
exec(compile(init,str(source),'exec'),scene)
root=scene['root']
view=scene['view']
assert view in ('phone','side','hands','rim')
close=view in ('hands','rim')
count=180 if close else 350
assert scene['todo']==list(range(count))
objects=scene['bot']+scene['moving']+[scene['sponge']]
take=scene['take']
original=np.load((root.parent if close else root)/'state.npz')['q'][take['indices']]
props=original[:,69:].reshape(count,-1,7)
n=props.shape[1]
assert np.array_equal(props[:,:,:3],scene['poses'][:,:,:3])
assert len(objects)==len(scene["bot"])+n
assert n==27
K=scene['camera_data']['K'];camera=scene['cam'];sc=scene['sc']
err=np.zeros(7)
foam=scene['sponge']
assert [o for o in sc.objects if o.type=='MESH' and scene['cell'].name in o.data.materials]==[foam]
mesh=foam.data
shape=scene['sample']
assert len(mesh.vertices)==shape.shape[1] and len(mesh.materials)==1
assert np.array_equal(np.array([p.vertices[:] for p in mesh.polygons]),scene['deform']['faces'])
xyz=np.empty_like(shape[0])
mesh.attributes['RestMetres'].data.foreach_get('vector',xyz.ravel())
assert np.array_equal(xyz,scene['rest'])
foam_err=0.
check_surface=view in ('phone','hands')
if check_surface:
    # Verify both sides of every edge, walk the graph, and test deformed
    # triangles independently of the tetrahedra used in the predictor.
    faces=scene['deform']['faces']
    a=faces.ravel()
    b=np.roll(faces,-1,axis=1).ravel()
    edge=set(zip(a,b))
    assert len(edge)==a.size and all((j,i) in edge for i,j in edge)
    graph=[[] for _ in xyz]
    for i,j in edge:graph[i].append(j)
    seen=set()
    todo=[0]
    while todo:
        i=todo.pop()
        if i not in seen:
            seen.add(i)
            todo.extend(graph[i])
    assert len(seen)==len(xyz)
    assert len(xyz)-len(edge)//2+len(faces)==2
    triangles=np.concatenate((faces[:,[0,1,2]],faces[:,[0,2,3]])).tolist()
    adjacent=[set(f) for f in triangles]
    plate=scene['moving'][0].data
    disk=np.array([v.co[:] for v in plate.vertices])
    disk_faces=[p.vertices[:] for p in plate.polygons]
    release=json.loads(((root.parent if close else root)/'release.json').read_text())
    departed=np.array([d['separated_step'] for d in release['plates']])
    jet_error=0.
    jet_hits=0
    self_hits=[]
    later=[]
for k in range(count):
    scene['update'](k)
    rendered=foam.evaluated_get(scene['bpy'].context.evaluated_depsgraph_get())
    rendered.data.vertices.foreach_get('co',xyz.ravel())
    foam_err=max(foam_err,float(np.max(np.abs(xyz-shape[k]))))
    M=np.array([np.asarray(o.matrix_world) for o in objects])
    desired=np.vstack((scene['frames'][k],scene['poses'][k]))
    if check_surface:
        center=desired[-1,:3]
        R0=desired[-1,3:].reshape(3,3)
        surface=BVHTree.FromPolygons(xyz.tolist(),triangles,all_triangles=True)
        if int(scene['owner'][k])==n-1:
            jet_hits+=1
            end=(scene['hit'][k]-center)@R0
            jet_error=max(jet_error,surface.find_nearest(Vector(end))[-1])
        for i,j in surface.overlap(surface):
            if i<j and adjacent[i].isdisjoint(adjacent[j]):
                self_hits.append((k,i,j))
        for i in np.flatnonzero(departed<=take['indices'][k]):
            dish=scene['poses'][k,i]
            delta=dish[:3]-center
            if np.linalg.norm(delta)>np.linalg.norm(xyz,axis=1).max()+.091:continue
            local=(disk@dish[3:].reshape(3,3).T+delta)@R0
            if surface.overlap(BVHTree.FromPolygons(local.tolist(),disk_faces)):
                later.append((k,int(i+1)))
    rot=np.array([np.asarray(Quaternion(row[3:]).to_matrix()) for row in props[k]])
    delta=[np.max(abs(M[:,:3,3]-desired[:,:3])),np.max(abs(M[:,:3,:3]-desired[:,3:].reshape(-1,3,3))),
           np.max(abs(M[-n:,:3,:3]-rot)),abs(scene['bottom']-float(take['floor']))]
    C=np.asarray(camera.matrix_world)
    if view=='phone':
        R=scene['extrinsic'][k];center=scene['cameras'][k]
        delta.extend([np.max(abs(C[:3,3]-center)),np.max(abs(C[:3,:3]-R.T@np.diag([1,-1,-1])))])
        campts=(props[k,:,:3]-center)@R.T@K.T
        xy=campts[:,:2]/campts[:,2:]
        uv=np.array([np.asarray(world_to_camera_view(sc,camera,Vector(row))) for row in M[-n:,:3,3]])
        px=np.c_[uv[:,0]*1080.,(1.-uv[:,1])*1920.]
        delta.append(np.max(abs(px-xy)))
    else:
        if k==0:fixed=C.copy()
        delta.extend([np.max(abs(C[:3,3]-fixed[:3,3])),np.max(abs(C[:3,:3]-fixed[:3,:3])),0.])
    err=np.maximum(err,delta)
report=dict(view=view,exposures=count,robot_meshes=len(scene['bot']),free_props=n,total_poses=count*len(objects),
            foam_objects=1,foam_vertices=len(xyz),foam_samples=len(xyz)*count,foam_vertex_max_error_m=foam_err,
            object_translation_max_m=err[0],object_rotation_max=err[1],
            rotation_vs_free_joint_max=err[2],floor_translation_max_m=err[3],camera_translation_max_m=err[4],
            camera_rotation_max=err[5],reprojection_vs_fitted_camera_max_px=(err[6] if view=='phone' else None))
if check_surface:
    report.update(connected_components=1,watertight=True,jet_hits=jet_hits,jet_endpoint_error_m=jet_error,
                  nonadjacent_crossings=len(self_hits),released_plate_mesh_crossings=later)
    print('First crossing pairs',self_hits[:6],flush=True)
print('Scene check',json.dumps(report),flush=True)
if check_surface:
    assert not self_hits and not later and jet_hits>0 and jet_error<1e-6
assert err[:6].max()<5.e-6 and err[6]<.01 and foam_err==0.
(root/f'{view}_check.json').write_text(json.dumps(report,indent=2))
