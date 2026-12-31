"""Brush contact ledger. Stains change only at loaded, sliding contact footprints."""
from full_drive import *
GRID=141
UV=np.linspace(-RAD,RAD,GRID)
du=UV[1]-UV[0]
gridx,gridy=np.meshgrid(UV,UV)
rd=np.hypot(gridx,gridy)
active=rd<=.060
disk=rd<=RAD
def stress_texture():
    from scipy.ndimage import gaussian_filter
    seed=np.random.default_rng(3009)
    return np.maximum(0.,(.66+gaussian_filter(seed.random(rd.shape)-.5,2.7)*1.48+.28*(seed.random(rd.shape)-.5))*np.clip((.071-rd)*79,0,1))
def texture():
    """A weak tea-coloured film in the well. Fixed independently of the scrub pattern."""
    from scipy.ndimage import gaussian_filter
    core=np.clip((.055-rd)/.017,0.,1.)
    seed=np.random.default_rng(230)
    z=gaussian_filter(seed.standard_normal(rd.shape),5.2)
    z=z/np.std(z)
    return np.clip(.33+.076*z,.12,.52)*core*core*(3.-2.*core)
def application(dose,step,x,y,r,normal,slip):
    # Soft circular pad patches. The section radius comes from the measured penetration.
    ix=np.searchsorted(UV,x-r)
    iy=np.searchsorted(UV,y-r)
    jx=np.searchsorted(UV,x+r,side='right')
    jy=np.searchsorted(UV,y+r,side='right')
    if ix>=jx or iy>=jy:return
    r2=(UV[None,ix:jx]-x)**2+(UV[iy:jy,None]-y)**2
    # Pressure proxy integrates to the solver normal force on each patch.
    w=np.sqrt(np.maximum(0.,1.-r2/r**2))
    dose[iy:jy,ix:jx]+=w*(step*slip*normal*1.5/(math.pi*r*r))
def map_strokes(hit,total=350,fps=30,origin=0,dt=DT):
    dose=np.zeros((GRID,GRID))
    start=texture()
    display=np.empty((total,GRID,GRID),'u1')
    j=0
    for k in range(total):
        while j<len(hit) and hit[j][0]<origin+round(k/dt/fps):
            application(dose,dt,*hit[j][1:])
            j+=1
        residue=np.exp(-dose/12.)
        display[k]=np.rint(np.clip(255*start*residue,0,255)).astype('u1')
    from_first=dict(full_area=100*np.mean(dose[disk]>0.),center_area=100*np.mean(dose[active]>0.),
            recorded_dose=100*np.mean(dose[disk]>=12.0),estimated_removal=100*(1.-(start*residue).sum()/start.sum()))
    return from_first,display,dose
def groups(m):
    label=np.full(m.nbody,-1)
    label[m.jnt_bodyid[69:-1]]=np.arange(m.njnt-70)
    names=[m.geom(i).name for i in range(m.ngeom)]
    has=lambda keys:np.array([s.startswith(keys) for s in names])
    return SimpleNamespace(names=names,plate=label[m.geom_bodyid],thumb=has('l_thumb'),finger=has(('l_index','l_middle','l_ring','l_pinky')),
           face=has('face'),pad=has('scrub_'),right_thumb=has('r_thumb'),right_finger=has(('r_index','r_middle','r_ring','r_pinky')),
           foam=m.body('sponge').id,groups=m.geom_contype&127)
def velocity(d,body,k,point,v=None):
    M=d.xmat[body].reshape(3,3)
    if v is None:v=d.qvel
    return v[k:k+3]+np.cross(M@v[k+3:k+6],point-d.xpos[body])
def pad_hit(m,d,t,face,pad,j,pos,force,dist,v=None):
    b=m.geom_bodyid[face]
    R=d.xmat[b].reshape(3,3)
    pt=R.T@(pos-d.xpos[b])
    if pt[2]-dist*.5<H-.0001 or dist>=0 or force<.006:return
    vf=velocity(d,b,69+6*j,pos,v)
    vp=velocity(d,m.geom_bodyid[pad],m.nv-6,pos,v)
    dv=R.T@(vp-vf)
    speed=math.hypot(*dv[:2])
    if speed<.025:return
    penetration=min(-dist,PADR)
    r=math.sqrt(penetration*(2*PADR-penetration))
    if r<.0003:return
    return (t,pt[0],pt[1],r,force,speed)
def pressure_trace(m,d,idx):
    I=groups(m)
    id=m.geom(f'face{idx}').id
    f=np.zeros(6)
    def observe(t):
        out=[]
        a=d.contact.geom
        ids=np.flatnonzero(((a==id).any(1))&I.pad[a].any(1))
        for j in ids:
            c=d.contact[j]
            mj.mj_contactForce(m,d,j,f)
            v=pad_hit(m,d,t,id,a[j,1] if a[j,0]==id else a[j,0],idx,c.pos,f[0],c.dist)
            if v:out.append(v)
        return out
    return observe
