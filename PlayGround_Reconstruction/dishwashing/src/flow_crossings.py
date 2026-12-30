"""Intersect one ballistic segment with moving plate and sponge surfaces.

Positions are expressed relative to the prop at each end. Use a linear
segment between these local positions over one short integration interval.
"""
import numpy as np

def slab(p,v,z0,z1):
    moving=np.abs(v)>1.e-15
    a=(z0-p)/np.where(moving,v,1.)
    b=(z1-p)/np.where(moving,v,1.)
    inside=(p>=z0)&(p<=z1)
    lo=np.where(moving,np.minimum(a,b),np.where(inside,-np.inf,np.inf))
    hi=np.where(moving,np.maximum(a,b),np.where(inside,np.inf,-np.inf))
    return lo,hi

def block(p,q,c,s):
    low,high=slab(p-np.asarray(c),q-p,-np.asarray(s),np.asarray(s))
    entry=np.maximum(0.,low.max(1))
    return np.where(entry<=np.minimum(1.,high.min(1)),entry,np.inf)

def cylinder(p,q,r,lo,hi):
    v=q-p
    enter,leave=slab(p[:,2],v[:,2],lo,hi)
    a=np.sum(v[:,:2]**2,axis=1)
    b=np.sum(v[:,:2]*p[:,:2],axis=1)
    c=np.sum(p[:,:2]**2,axis=1)-r*r
    discr=b*b-a*c
    delta=np.sqrt(np.maximum(discr,0.))
    moving=a>1.e-25
    scale=np.where(moving,a,1.)
    start=np.where(moving,(-b-delta)/scale,-np.inf)
    end=np.where(moving,(-b+delta)/scale,np.inf)
    u=np.maximum(0.,np.maximum(start,enter))
    ok=np.where(moving,discr>=0,c<=0)&(u<=np.minimum(1.,np.minimum(end,leave)))
    top=ok&(v[:,2]<0)&(enter>=0.)&(start<=enter)
    return np.where(ok,u,np.inf),top

def intercept(p,q,j,hand,h,pitch,foot):
    if j==hand:
        body=block(p,q,[0,0,.005],[.033,.043,.024])
        face=block(p,q,[0,-.0085,-.0265],[.039,.0675,.0075])
        return np.minimum(body,face),np.zeros(len(p),bool)
    t,front=cylinder(p,q,.090,-h,h)
    ring,_=cylinder(p,q,foot,h-pitch,-h)
    return np.minimum(t,ring),front&(t<=ring)

def first(p,q,t,positions,rotations,h,pitch,foot):
    n=positions.shape[1]-1
    closest=np.full(len(t),np.inf)
    which=np.full(len(t),-1,int)
    upper=np.zeros(len(t),bool)
    local=np.zeros_like(p);motion=np.zeros_like(p)
    def convert(w,ix,j):
        return np.einsum('ni,nij->nj',w-positions[ix,j],rotations[ix,j])
    for j in range(n,-1,-1):
        a=p[:,2]-positions[t,j,2]
        b=q[:,2]-positions[t+1,j,2]
        candidates=np.flatnonzero((np.minimum(a,b)<.098)&(np.maximum(a,b)>-.098))
        if not len(candidates):continue
        ix=t[candidates]
        start=convert(p[candidates],ix,j)
        end=convert(q[candidates],ix+1,j)
        u,front=intercept(start,end,j,n,h,pitch,foot)
        wins=u<closest[candidates]
        sel=candidates[wins]
        closest[sel]=u[wins]
        which[sel]=j;upper[sel]=front[wins]
        motion[sel]=end[wins]-start[wins]
        local[sel]=start[wins]+motion[sel]*u[wins,None]
    return closest,which,upper,local,motion

def tests():
    # A 10 mm vertical segment crosses a thin plate without either endpoint inside.
    def point(h,x=0):return np.array([[float(x),0.,h]])
    n=3;z=np.zeros((2,n,3));z[:,0,2]=-.00765;z[:,2,0]=.2
    R=np.broadcast_to(np.eye(3),(2,n,3,3))
    def case(p,q):return first(p,q,np.array([0]),z,R,.00195,.00765,.062)
    f,j,w,*_=case(point(.005),point(-.014))
    assert j[0]==1 and w[0] and abs(f[0]-(.005-.00195)/.019)<1e-10
    assert case(point(-.015),point(.006))[2][0]==False
    assert case(point(.005,.099),point(-.011,.099))[1][0]==-1
    z[:,2,0]=0.;z[:,2,2]=.041
    assert case(point(.012),point(-.006))[1][0]==2
    z[:,2,0]=.2;z[1,1,2]=.006
    f,j,w,*_=case(point(.004),point(.002))
    assert j[0]==1 and w[0] and 0.<f[0]<1.
    print('Crossing checks passed')
if __name__=='__main__':tests()
