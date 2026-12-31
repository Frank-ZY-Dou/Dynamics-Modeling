"""Check the upgraded grip and the rinse in a new continuous rollout."""
from full_clean import map_strokes
from pathlib import Path
import numpy as np,json,sys
p=Path(sys.argv[1])
a=json.loads((p/'audit.json').read_text());jets=a['rinse']
take=np.load(p/'take.npz');s=take['stain']
sets=np.load(p/'contacts.npz')
report={}
for j in range(19,26):
    _,before,_=map_strokes(sets['spots%d'%j],total=350,origin=int(take['indices'][0]))
    after=s[:,j]
    assert (after<=before).all()
    wet=np.flatnonzero((after!=before).any((1,2)))
    if j==19:
        assert len(wet)
        report.update(first_changed_plate20_frame=int(wet[0]),end_unrinsed_intensity=int(before[-1].sum()),
                      end_rinsed_intensity=int(after[-1].sum()),plate20_incident_ml=jets['reserve'][0]['incident_ml'])
    else:assert not len(wet) and jets['reserve'][j-19]['incident_ml']==0
assert abs(jets['incident_ml']-jets['thrown_incident_ml']-report['plate20_incident_ml'])<1e-6
assert jets['passed_face_between_samples']>0
report.update(unchanged_dry_dishes=list(range(21,27)),first_contact_sweep=True,jet=jets)
(p/'water_check.json').write_text(json.dumps(report,indent=2))
print('reserve',report['first_changed_plate20_frame'],report['plate20_incident_ml'])
for j in (16,17,18):
    z=a['plates'][j]
    print(j+1,z['full_area'],z['model_removal_with_rinse_pct'],z['center_area'],z['unsupported_pinch_ms'])
