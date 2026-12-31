"""Check local WUJI assets, then compare both exported hands with their MuJoCo meshes."""
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from robot import WU
from full_station import station_model


def verify(folder):
    src=Path(__file__).resolve().parent
    manifest=src/'hand-assets.json'
    if not manifest.exists():
        manifest=src.parent/'hand-assets.json'
    data=json.loads(manifest.read_text())
    assert len(data['files'])==len({k for k,_,_ in data['files']})==56
    for name,size,digest in data['files']:
        f=WU/name
        assert f.stat().st_size==size and hashlib.sha256(f.read_bytes()).hexdigest()==digest,name
    m=station_model()
    result=dict(commit=data['commit'],verified_files=len(data['files']),source=data['source'])
    with np.load(folder/'meshes.npz') as exported:
        names=exported['names'].tolist()
        for side in ('left','right'):
            root=ET.parse(WU/'mjcf'/(side+'.xml')).getroot()
            assert root.get('model')=='wujihand2_2-'+side
            joints=[el.get('name') for el in root.findall('.//worldbody//joint')]
            assert len({m.joint(n).id for n in joints})==20
            meshes=root.findall('asset/mesh')
            assert len({g.get('name') for g in meshes})==27
            for g in meshes:
                name=g.get('name')
                assert names.count(name)==1
                slot=names.index(name)
                j=m.mesh(name).id
                start=m.mesh_vertadr[j]
                assert np.array_equal(exported['v'+str(slot)],m.mesh_vert[start:start+m.mesh_vertnum[j]]),name
                start=m.mesh_faceadr[j]
                assert np.array_equal(exported['f'+str(slot)],m.mesh_face[start:start+m.mesh_facenum[j]]),name
            result[side]=dict(model=root.get('model'),joints=len(joints),rendered_meshes_verified=len(meshes))
    report=folder/'wuji_check.json'
    if report.exists():
        assert json.loads(report.read_text())==result
    else:
        report.write_text(json.dumps(result,indent=2))
    print('Hand checks passed',result)


if __name__=='__main__':
    verify(Path(sys.argv[1]))
