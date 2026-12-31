"""Gravity-driven tap, splashes and drainage on the tracked dishes. Appearance only."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

G=9.81
TAP=np.array([.486,.105,.968])
V=np.array([-.441,-.625,-1.21])
def path(t):
    return TAP+np.asarray(t)[...,None]*V-.5*G*np.asarray(t)[...,None]**2*[0,0,1.]
def render(folder):
    rng=np.random.default_rng(217)
    take=np.load(folder/'take.npz');pos=take['objects'];f=int(take['fps']);t=take['turns']
    n=pos.shape[1]-1
    streams=[];targets=[];hit=[];rivulets=[];all_drop=[]
    now=[]
    centers=pos[:,:,:3];rot=pos[:,:,3:].reshape(len(pos),n+1,3,3)
    velocities=np.gradient(centers,1/f,axis=0)
    act=np.load(folder/"contacts.npz")["dish"]
    origin=int(take['indices'][0])
    hz=1./float(np.load(folder/"state.npz")["dt"])
    for k in range(len(pos)):
        time=k/f
        # First intersection of the accelerating stream with the sponge or any finite disk.
        times=np.linspace(0,.29,275);jet=path(times)
        hi=np.flatnonzero(jet[:,2]<float(take["floor"]))[0]
        owner=-1
        for j in range(n+1):
            rel=(jet[:hi]-centers[k,j])@rot[k,j]
            if j==n:
                inside=np.all(abs(rel-[0.,0.,.005])<[.033,.043,.024],axis=1)
                inside|=np.all(abs(rel+[0.,.0085,.0265])<[.039,.0675,.0075],axis=1)
            else:inside=(np.linalg.norm(rel[:,:2],axis=1)<.089)&(abs(rel[:,2])<float(take["h"])+.0006)
            idx=np.flatnonzero(inside)
            if len(idx):hi=int(idx[0]);owner=j
        along=np.linspace(0,times[hi],40)
        xyz=path(along)
        xyz[:,:2]+=.0011*np.column_stack([np.cos(123*(time-along)),np.sin(195*(time-along))])*np.linspace(0,1,len(xyz))[:,None]
        radius=.0065*np.sqrt(-V[2]/(-V[2]+G*along))*(1+.066*np.sin(79*(time-along)))
        streams.append(np.c_[xyz,radius])
        edge=xyz[-1]
        targets.append(owner);hit.append(edge)
        normal=rot[k,owner,:,2].copy() if owner>=0 else np.array([0.,0.,1.])
        if normal[2]<0:normal=-normal
        drift=velocities[k,owner] if owner>=0 else 0.
        for i in range(19):
            angle=rng.uniform(-np.pi,np.pi)
            v=rng.uniform(.12,.59)*np.array([np.sin(angle),np.cos(angle),rng.uniform(-.3,.4)])+normal*rng.uniform(.11,.78)+.21*drift
            now.append((time-rng.uniform(0,1/f),edge+.003*normal,v,rng.uniform(.0006,.0019)))
        # Surface spray is emitted only when the scouring pad is loaded and moving.
        segment=act[origin+round(k*hz/f):origin+round((k+1)*hz/f),:,5]
        if len(segment) and segment.max()>.15:
            j=int(segment.max(0).argmax())
            c=centers[k,-1]-rot[k,-1,:,2]*.033
            speed=velocities[k,-1]-velocities[k,j]
            for h in range(int(15*min(np.linalg.norm(speed),1.5))):
                theta=rng.uniform(-np.pi,np.pi)
                unit=rot[k,-1]@np.array([np.sin(theta),np.cos(theta),0.])
                vv=.62*speed+unit*rng.uniform(.31,.96)+np.array([0.,0.,rng.uniform(.12,.84)])
                now.append((time-rng.uniform(0,1/f),c+.043*unit,vv,rng.uniform(.00033,.00105)))
        lines=[]
        for j in range(n):
            M=rot[k,j]
            if j>=len(t) or not (t[j]-.092*f<k<t[j]+.214*f):continue
            slope=np.linalg.norm(M[2,:2])
            if slope<.085:continue
            vec=-M[2,:2]/slope
            for side in [-.027,.001,.019]:
                lip=centers[k,j]+M@np.r_[.085*vec+side*np.array([-vec[1],vec[0]]),.006]
                v=M@np.r_[vec*(.25+.25*slope),-.085]+.52*velocities[k,j]
                for b in range(7):
                    now.append((time-rng.uniform(0,1/f),lip,v+rng.normal(0,.138,3),rng.uniform(.00082,.0023)))
                dt=np.linspace(0,.061,13)
                x=lip+dt[:,None]*(v-.79*velocities[k,j])-.5*G*dt[:,None]**2*[0,0,1.]
                lines.append(np.c_[x,(.0042+.017*side)*(1-dt/.070)])
        rivulets.append((lines+[np.zeros((13,4))]*3)[:3])
        on=[];drop=[]
        for t0,p,v,r in now:
            dt=time-t0
            xyz=p+v*dt-.5*G*dt**2*np.array([0,0,1])
            if dt>.35 or xyz[2]<.500:continue
            if dt>.035:
                delta=centers[k,:n]-xyz
                if np.any((np.linalg.norm(delta[:,:2],axis=1)<.084)&(np.abs(delta[:,2])<.017)):continue
            on.append((t0,p,v,r));drop.append(np.r_[xyz,r])
        now=on
        all_drop.append((drop+[np.zeros(4)]*355)[:355])
    print('Water first hits',np.unique(targets,return_counts=True))
    np.savez(folder/'flow.npz',jet=streams,runoff=rivulets,drop=all_drop,owner=targets,impact=hit)
if __name__=='__main__':render(Path(sys.argv[1]))
