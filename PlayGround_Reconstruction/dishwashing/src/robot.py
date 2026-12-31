"""Build the actual 29-DoF G1 kinematic model with independent 20-DoF WUJI 2.2 hands.
Only the two passive rubber hand shapes are replaced. No robot command interface."""
import os,sys,json,copy,hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R

G1=Path(os.environ['G1_XML']).expanduser().resolve()
WU=Path(os.environ['WUJI_DIR']).expanduser().resolve()
fmt=lambda a:' '.join('%0.10g'%v for v in a)
quat=lambda M: np.roll(R.from_matrix(M).as_quat(),1)
def build():
    root=ET.parse(G1).getroot()
    root.set('model','G1 / WUJI Hand 2.2 | wash station')
    root.find('compiler').attrib.pop('meshdir',None)
    opts=ET.SubElement(root,'option',timestep='.002',integrator='implicitfast',cone='elliptic',iterations='30')
    assets=root.find('asset')
    for mesh in list(assets.findall('mesh')):
        if 'rubber_hand' in mesh.get('name'):assets.remove(mesh)
        else:mesh.set('file',str(G1.parent/'assets'/mesh.get('file')))
    pelvis=root.find('worldbody/body')
    pelvis.remove(pelvis.find('freejoint'))
    actuators=ET.SubElement(root,'actuator')
    for geom in root.iter('geom'):
        if geom.get('class')=='collision' or geom.get('contype')=='1':
            geom.set('contype','0');geom.set('conaffinity','0')
    manifest=Path(__file__).with_name("hand-assets.json")
    files=json.loads(manifest.read_text())
    for name,n,d in files['files']:
        path=WU/name
        if path.stat().st_size!=n or hashlib.sha256(path.read_bytes()).hexdigest()!=d: raise ValueError(name)
    for side,sign in (('left',1),('right',-1)):
        doc=ET.parse(WU/'mjcf'/f'{side}.xml').getroot()
        assert doc.get('model')=='wujihand2_2-'+side
        wrist=root.find(f".//body[@name='{side}_wrist_yaw_link']")
        for child in list(wrist):
            if 'hand' in child.get('mesh','') or child.get('name','').endswith(('_palm','_hand_collision')):wrist.remove(child)
        for el in doc.find('asset'):
            if el.tag=='mesh': el.set('file',str(WU/'meshes'/side/el.get('file')))
            elif root.find(f"./asset/material[@name='{el.get('name')}']") is not None:continue
            assets.append(el)
        mount=doc.find('worldbody/body')
        mount.set('pos',fmt([.0415,sign*.003,0]))
        mount.set('quat',fmt(quat(np.array([[0.,0.,-1.],[-sign,0.,0.],[0.,sign,0.]]))))
        for body in mount.iter('body'):
            for geom in list(body.findall('geom')):
                if geom.get('group')=='2':body.remove(geom)
                else:geom.set('group','2')
        wrist.append(mount)
        for motor in doc.find('actuator'):actuators.append(motor)
        for transducer in doc.find('sensor'):root.find('sensor').append(transducer)
        for ex in doc.find('contact'):root.find('contact').append(ex)
    return root
def group(model,side):
    names=[side+'_'+name+'_joint' for name in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]
    return np.array([model.joint(n).qposadr[0] for n in names])
def hand(model,side):
    return np.array([int(model.joint(i).qposadr[0]) for i in range(model.njnt) if model.joint(i).name.startswith(side[0]+'_')])
def pose(model):
    d=mj.MjData(model)
    for side,s in [('left',1),('right',-1)]:
        d.qpos[group(model,side)]=[-.67,s*.35,s*.05,.04,-s*.38,.18,-s*.33]
    d.qpos[model.joint('waist_pitch_joint').qposadr[0]]=.31
    mj.mj_forward(model,d)
    return d
def wpose(d,s):
    b=d.body(s+'_wrist_yaw_link')
    return b.xpos.copy(),b.xmat.copy().reshape(3,3)
