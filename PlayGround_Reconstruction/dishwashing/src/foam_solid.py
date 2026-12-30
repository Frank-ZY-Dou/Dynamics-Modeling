"""A single connected volume of wet foam in the co-moving sponge frame.

N, mm, seconds. The rigid motion and contact loads are MuJoCo results. The local
deformation solve is one-way. Six constraints project out the rigid modes only.
"""
from pathlib import Path
from itertools import permutations,product
import json,sys,os
import numpy as np
from scipy.sparse import coo_matrix,bmat,diags,csr_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

N=np.array([8,12,6],int)
HALF=np.array([41.,56.,32.])
CENTER=np.array([0.,-8.,-2.])
DT=1./300.
E=float(os.getenv('FOAM_E','0.035'))
NU=.176
TAU=.015
MASS=.047
RADIUS=16.

def material(q):
    x=q*HALF
    # The same rounded exterior runs continuously from the grip to the wash side.
    rem=x-np.clip(x,-HALF+RADIUS,HALF-RADIUS)
    s=np.max(np.abs(rem),axis=1)/np.maximum(1e-9,np.linalg.norm(rem,axis=1))
    pos=x-rem+rem*s[:,None]
    u,v,w=q.T
    # More of the foam projects past the little finger than past the index.
    # Taper that end towards the palm, keeping both side walls continuous.
    tip=np.minimum(v,0.)**4
    palm=(w+1.)*.5
    pos[:,0]*=(1.-.10*v**4-.052*w*w)
    pos[:,1]*=(1.-.064*u**2-.045*palm**2)
    pos[:,1]+=9.*tip*palm**2
    pos[:,2]-=(3.6*u**2+3.2*v**4+9.5*tip)*palm
    return pos+CENTER

def volume():
    shape=tuple(N+1)
    nodes=np.indices(shape).reshape(3,-1).T
    p=material(2.*nodes/N-1.)
    cells=np.indices(tuple(N)).reshape(3,-1).T
    sections=[]
    for axis in permutations(range(3)):
        moves=np.vstack([np.zeros((1,3),int),np.cumsum(np.eye(3,dtype=int)[list(axis)],axis=0)])
        sections.append(np.ravel_multi_index((cells[:,None,:]+moves).transpose(2,0,1),shape))
    tet=np.concatenate(sections)
    outer=np.flatnonzero(((nodes==0)|(nodes==N)).any(1))
    return p,tet,outer

def grad(p,tet):
    dx=p[tet[:,1:]]-p[tet[:,0],None,:]
    det=np.linalg.det(dx)
    assert np.min(np.abs(det))>.25,np.min(np.abs(det))
    g=np.linalg.inv(dx).transpose(0,2,1)
    return np.concatenate([-g.sum(1,keepdims=True),g],axis=1),abs(det)/6.,det

def stiffness(p,tet):
    G,vol,det=grad(p,tet)
    # Isotropic linear elasticity integrated exactly in each linear tetrahedron.
    mu=E/(2*(1+NU));lam=E*NU/((1+NU)*(1-2*NU))
    A=lam*np.einsum('tai,tbj->taibj',G,G)+mu*np.einsum('taj,tbi->taibj',G,G)
    A+=mu*np.einsum('tab,ij->taibj',G@G.transpose(0,2,1),np.eye(3))
    m=np.bincount(tet.ravel(),weights=np.repeat(vol*.25,4));m*=MASS*1.e-3/m.sum()
    dof=(3*tet[:,:,None]+np.arange(3)).reshape(-1,12)
    ij=(np.repeat(dof,12,axis=1).ravel(),np.tile(dof,(1,12)).ravel())
    K=coo_matrix(((A.reshape(-1,144)*vol[:,None]).ravel(),ij),shape=(p.size,p.size)).tocsr()
    return K,m,det

def tractions(t,p,outer,number):
    # Distribute local point forces over a compliant footprint on the outer nodes.
    a=np.load(t/'tractions.npz')['rows']
    a=a[a[:,4]>.0001]
    ids=(a[:,0]/6).astype(int)
    assert ids.max()<number
    rhs=np.zeros((number,len(outer),3));tree=cKDTree(p[outer])
    for start in range(0,len(a),12000):
        rows=a[start:start+12000];k=ids[start:start+12000]
        dist,nn=tree.query(rows[:,6:9],k=24)
        width=np.where(rows[:,1]==8,10.8,9.7)
        w=np.exp(-.5*(dist/width[:,None])**2)
        w/=w.sum(1,keepdims=True)
        for i in range(3):
            np.add.at(rhs[:,:,i],(k[:,None],nn),w*rows[:,12+i,None])
    signal=np.stack([np.bincount(ids,weights=a[:,4]*(a[:,1]==g),minlength=number) for g in (2,8)],axis=-1)
    # Opposing components across the two hand contact walls drive the
    # unresolved bending of the free end. Ignore unilateral acceleration.
    side=[]
    for sign in (-1,1):
        weight=(a[:,1]==8)*(a[:,6]*sign>0)*np.maximum(0.,-sign*a[:,12])
        side.append(np.bincount(ids,weights=weight,minlength=number))
    pinch=np.minimum(*side)
    return rhs,np.column_stack((signal,pinch))

def bend_mode(signal):
    # Reduced, damped post-buckling response of the gripped wet foam.
    # The plate reaction flattens the crease as the foam bears on the dish.
    # These force scales are appearance estimates, not identified constants.
    state=np.zeros(2);out=[]
    for dish,hand,pinch in signal:
        state+=(1.-np.exp(-DT/np.array([.014,.032])))*([dish,pinch]-state)
        support=state[0]/(state[0]+8.)
        curl=np.tanh(state[1]/10.)*(1.-.9*support)
        out.append((curl,support))
    return np.array(out)

def bend(x,q,curl,support):
    u,v,w=q.T
    low=smooth01((.6-w)/1.6)
    end=smooth01((-v-.18)/.82)
    fold=np.exp(-((u-.07*v)/.31)**2)
    # Keep the top at the fingertips. Turn the unsupported lower lip
    # inwards and carry a smooth valley across the end of the same mesh.
    x[:,2]+=curl*low*((8.5+10.*end)*fold+1.2*u*u)
    x[:,1]+=curl*end*(.3+.7*low)*(3.+11.*fold)
    x[:,0]-=curl*low*(5.4*u+3.8*u*(1.-u*u))
    # Lateral spreading in compression, concentrated below the grip.
    spread=support*np.exp(-((w+.48)/.38)**2)
    x[:,0]+=3.6*u*spread
    x[:,1]+=2.8*v*spread

def solve(t,steps):
    p,tet,ids=volume()
    K,m,det=stiffness(p,tet)
    center=np.average(p,axis=0,weights=m)
    modes=np.column_stack([np.repeat(np.eye(3)[None],len(p),axis=0).reshape(-1,3),
                np.stack([np.cross(e,p-center) for e in np.eye(3)],axis=2).reshape(-1,3)])
    mass=m.repeat(3)
    R=modes*mass[:,None]
    R/=np.linalg.norm(R,axis=0)
    drag=K*(TAU/DT)
    D=mass/DT**2
    C=csr_matrix(R)
    lu=splu(bmat([[K+drag+diags(D),C],[C.T,None]],format='csc'))
    rhs,signal=tractions(t,p,ids,steps)
    u=np.zeros(p.size);old=np.zeros_like(u);f=np.zeros((len(p),3))
    track=np.empty((steps,len(p),3))
    for i,point in enumerate(rhs):
        f[ids]=point
        b=f.ravel()+D*(2*u-old)+drag@u
        new=lu.solve(np.r_[b,np.zeros(6)])[:-6]
        old,u=u,new
        track[i]=u.reshape(-1,3)
    # Nonlinear mode reduction. Scale the elastic predictor smoothly as the most
    # compressed principal axis approaches foam densification. The full traction
    # goes into the predictor. Rigid modes remain orthogonal after this step.
    lim=.52
    g=grad(p,tet)[0]
    factors=[]
    for i in range(0,len(track),36):
        U=track[i:i+36]
        F=U[:,tet].swapaxes(2,3)@g
        e=.5*(F+F.swapaxes(2,3))
        severe=np.max(np.abs(np.linalg.eigvalsh(e)),axis=(1,2))
        factors.extend((1.+(severe/lim)**4)**(-.25))
    track*=np.array(factors)[:,None,None]
    jac=[]
    for i in range(0,len(track),48):
        x=track[i:i+48]+p
        detnow=np.linalg.det(x[:,tet[:,1:]]-x[:,tet[:,0],None,:])
        jac.append((detnow/det).min(axis=1))
    jac=np.concatenate(jac)
    print('tetrahedra',len(tet),'min determinant ratio',jac.min(),'displacement mm',
            np.percentile(np.linalg.norm(track,axis=2).max(1),[1,50,95,100]).round(2),flush=True)
    print('forces N',np.percentile(signal,[0,20,50,90,99,100],axis=0).round(2),flush=True)
    assert jac.min()>.085
    return track,signal,jac

def surface():
    D=N*3
    grid=np.indices(tuple(D+1)).reshape(3,-1).T
    skin=((grid==0)|(grid==D)).any(1)
    index=np.full(len(grid),-1,int);index[skin]=np.arange(skin.sum())
    q=grid[skin]/D*2.-1.
    quads=[]
    for i in range(3):
        a,b=(i+1)%3,(i+2)%3
        for s in [0,D[i]]:
            origins=grid[(grid[:,i]==s)&(grid[:,a]<D[a])&(grid[:,b]<D[b])]
            corner=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]])[:,np.argsort([a,b,i])]
            ids=origins[:,None,:]+corner[None,:,:]
            quad=index[np.ravel_multi_index(ids.transpose(2,0,1),tuple(D+1))]
            quads.append(quad if s else quad[:,::-1])
    faces=np.vstack(quads).astype('i')
    edges=np.sort(np.stack([faces.ravel(),np.roll(faces,1,axis=1).ravel()],1),axis=1)
    edge,count=np.unique(edges,axis=0,return_counts=True)
    assert faces.min()>=0 and (count==2).all() and len(q)-len(edge)+len(faces)==2
    return q,faces,edge

def smooth01(v):
    a=np.clip(v,0.,1.)
    return a*a*(3.-2.*a)

def plate_boundary(x,rest,plates,center,R):
    # A unilateral boundary at the actual dish surface. Extend the pressure
    # smoothly beyond its rim instead of shrinking the entire foam uniformly.
    rel=(plates[:,:3]-center)*1000.
    z=plates[:,[5,8,11]]
    nz=z@R
    dist=(z*rel).sum(1)
    use=(nz[:,2]>.55)&(dist<0)&(dist>-65)&(np.linalg.norm(rel,axis=1)<173)
    support=np.full(len(x),-1.e3)
    for j in np.where(use)[0]:
        n=nz[j]
        h=(dist[j]+1.81-x[:,:2]@n[:2])/n[2]
        if h.max()<-44:continue
        off=x[:,:2]-(rel[j]@R)[:2]
        rr=np.sqrt((off**2).sum(1)+(h-(rel[j]@R)[2])**2)
        h-=np.maximum(rr-89.7,0.)*.56
        support=np.maximum(support,h)
    # Ease the boundary correction into the interior and preserve the round heel.
    base=-34.
    target=np.minimum(support,-12.)
    lo=smooth01((-rest[:,2]-7.)/27.)
    engagement=smooth01((support-base+1.45)/1.45)
    z0=np.maximum(rest[:,2],target)
    x[:,2]+=lo*engagement*(z0-x[:,2])
    x[:,2]=np.maximum(x[:,2],target)
    return support

def interp(shape,q):
    coords=((q+1.)*(N*.5)).T
    A=shape.reshape((*tuple(N+1),3))
    return np.column_stack([map_coordinates(A[...,i],coords,order=3,prefilter=False,mode='nearest') for i in range(3)])

def hand_shapes(t):
    # Robot meshes in body-local frames. Plane supports model the same convex
    # hulls as the collision calculation, sampled in a dense set of directions.
    geom=np.load(t/'meshes.npz');out=[]
    phi=np.arange(146)*2.399963229728653;z=np.linspace(-1.,1.,len(phi))
    r=np.sqrt(1-z*z);dirs=np.c_[r*np.cos(phi),r*np.sin(phi),z]
    dirs=np.vstack([dirs,np.eye(3),-np.eye(3)])
    for i,n in enumerate(geom['names']):
        if not str(n).startswith('r_'):continue
        v=1000.*geom['v'+str(i)]
        hs=(v@dirs.T).max(0)
        out.append((i,v.min(0),v.max(0),dirs,hs))
    return out

def hand_boundary(x,joints,shapes,ctr,R,G):
    # Resolve the geometric part of finger compression inside the rounded
    # surface. Carry the displacement into neighbouring foam cells.
    radial=CENTER-x
    radial/=np.linalg.norm(radial,axis=1)[:,None]
    pen=np.zeros(len(x))
    for idx,lo,hi,directions,hs in shapes:
        s=joints[idx];rot=R.T@s[3:].reshape(3,3)
        loc=(s[:3]-ctr)@R*1000.
        if np.linalg.norm(loc)>115.+np.max(abs(hi-lo)):continue
        local=(x-loc)@rot
        selected=np.flatnonzero(((local>lo-.25)&(local<hi+.25)).all(axis=1))
        if not len(selected):continue
        gap=hs-local[selected]@directions.T
        mask=gap.min(1)>.0
        if not mask.any():continue
        selected=selected[mask]
        den=(radial[selected]@rot)@directions.T
        deep=(gap[mask]/np.maximum(den,1e-6)).min(1)
        pen[selected]=np.maximum(pen[selected],deep)
    offset=pen.copy()
    for _ in range(6):offset=np.maximum(pen,.97*(G@offset))
    x+=radial*offset[:,None]
    return float(pen.max())

def write_take(t,shapes,track,signal,jac,sub='shape'):
    take=np.load(t/'take.npz')
    indices=take['indices'];assert not (indices%6).any()
    props=take['objects'];hands=take['robot']
    q,faces,edges=surface()
    G=coo_matrix((np.ones(len(edges)),edges.T),shape=(len(q),len(q)))
    G=G.tocsr()+G.T.tocsr()
    G=diags(1./np.asarray(G.sum(1)).ravel())@G
    rest=material(q)
    diag=[];xyz=[]
    modes=bend_mode(signal)
    centre=np.argmin(np.linalg.norm(rest-[0.,-8.,-34.],axis=1))
    top=np.argmin(np.linalg.norm(rest-[0.,-8.,30.],axis=1))
    under=(rest[:,2]<-33.8)
    for k,step in enumerate(indices):
        s=step//6
        ctr=props[k,-1,:3];R=props[k,-1,3:].reshape(3,3)
        u=interp(track[s],q)
        x=rest+u
        bend(x,q,*modes[s])
        grip=hand_boundary(x,hands[k],shapes,ctr,R,G)
        support=plate_boundary(x,rest,props[k,:-1],ctr,R)
        # Projecting at the boundary may cause an exactly flat portion.
        # Preserve the support at each point while softening the rim transition.
        for _ in range(2):
            x=.8*x+.2*(G@x)
            x[:,2]=np.maximum(x[:,2],np.minimum(support,-12.))
        height=x[top,2]-x[centre,2]
        pressed=float((x[under,2]-rest[under,2]).max())
        diag.append([k,step,*signal[s,:2],height,pressed,grip,np.linalg.norm(x-rest,axis=1).max(),signal[s,2],*modes[s],*np.ptp(x,axis=0)])
        xyz.append(x)
    xyz=np.array(xyz)
    assert np.isfinite(xyz).all()
    a=xyz[:,faces[:,0]]
    b=xyz[:,faces[:,1]]
    c=xyz[:,faces[:,2]]
    d=xyz[:,faces[:,3]]
    norm=np.cross(c-a,d-b)
    vol=np.einsum('fqi,fqi->f',norm,a+b+c+d)/24.
    assert vol.min()>0
    area=np.linalg.norm(norm,axis=2)/2.
    diag=np.array(diag)
    np.savez_compressed(t/(sub+'.npz'),vertices=(xyz*.001).astype('f'),faces=faces,reference=(rest*.001).astype('f'),indices=indices,diag=diag)
    np.savetxt(t/(sub+'.csv'),diag,delimiter=',',fmt='%.6f',header='frame,solver_step,dish_N,hand_N,centre_height_mm,peak_underface_lift_mm,grip_correction_mm,max_surface_displacement_mm,pinch_N,curl,spread,width_mm,length_mm,height_mm',comments='')
    summary=dict(fps=int(take['fps']),frames=len(indices),vertices=len(rest),quads=len(faces),rest_span_mm=np.ptp(rest,axis=0).tolist(),
        min_face_mm2=float(area.min()),min_volume_ml=float(vol.min()/1000),max_volume_ml=float(vol.max()/1000),
        min_cell_ratio=float(jac.min()),min_centre_mm=float(diag[:,4].min()),max_centre_mm=float(diag[:,4].max()),
        peak_underface_lift_mm=float(diag[:,5].max()),max_grip_correction_mm=float(diag[:,6].max()),
        max_surface_mm=float(diag[:,7].max()),median_span_mm=np.median(diag[:,-3:],axis=0).tolist(),
        strongest_press_frame=int(diag[:,2].argmax()))
    print(t.name,summary,flush=True)
    return summary

def build(t,field=None):
    n=len(np.load(t/'state.npz')['control'])//6
    if field:
        tmp=np.load(t/field);u,signal,jac=tmp['u'],tmp['force'],tmp['jac']
    else:u,signal,jac=solve(t,n)
    hands=hand_shapes(t)
    info=dict(motion_source='Motor replay, 1800 Hz',load_hz=300,removal='No rigid modes in the local solve',
              E_kPa=1000*E,poisson_ratio=NU,relaxation_ms=1000*TAU,wet_mass_kg=MASS,
              one_way=True,mesh_components=1,pressure_sites=84,coarse_tetrahedra=int(np.prod(N)*6),
              reduced_bending='Opposing hand traction and plate support, filtered at 300 Hz')
    info['main']=write_take(t,hands,u,signal,jac)
    info['detail']=write_take(t/'first',hands,u,signal,jac)
    a=np.load(t/'shape.npz');b=np.load(t/'first/shape.npz')
    both,i,j=np.intersect1d(a['indices'],b['indices'],return_indices=True)
    err=abs(a['vertices'][i]-b['vertices'][j]).max()
    assert len(both)==10 and err<2e-6,err
    info['overlap_max_mm']=float(err*1000)
    (t/'foam_check.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':build(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else None)
