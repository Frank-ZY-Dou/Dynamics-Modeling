"""Manual comparison marks used for offline scoring. Forward dynamics does not import this module."""
from pathlib import Path
import json,csv,sys
import numpy as np
# Transcribed rough XY landing estimates from the earlier contact sheets.
# The source has a single moving camera and many occlusions. These are not triangulated.
XY=np.array([
 [.452,.248],[.461,.262],[.464,.295],[.393,.251],[.431,.271],[.373,.244],[.278,.247],
 [.326,.318],[.372,.284],[.413,.254],[.470,.286],[.462,.253],[.455,.284],[.416,.251],
 [.423,.258],[.446,.286],[.357,.26],[.370,.274],[.211,.267]])
def compare(root):
    A=json.loads((root/'audit.json').read_text())
    rows=A['plates']
    def values(name):return np.array([p[name] for p in rows])
    settled=np.c_[values('final_x_m'),values('final_y_m')]
    arrival=np.c_[values('impact_x_m'),values('impact_y_m')]
    initial=np.linalg.norm(arrival-XY,axis=1)*100
    last=np.linalg.norm(settled-XY,axis=1)*100
    with open(root/'landings.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['plate','rough_target_x_m','rough_target_y_m','rear_contact_x_m','rear_contact_y_m','arrival_diff_cm','final_x_m','final_y_m','final_diff_cm'])
        for i in range(19):w.writerow([i+1,*np.round([*XY[i],*arrival[i],initial[i],*settled[i],last[i]],6)])
    pose=np.load(root/'pose.npz')
    reference=np.load(Path(__file__).resolve().parents[1]/"inputs"/"pose.npz")
    assert all(np.array_equal(reference[k],pose[k]) for k in ("K","R","C"))
    z=np.load(root/'contacts.npz')['hand']
    stats=dict(mean_first_rear_contact_diff_cm=initial.mean(),mean_final_diff_cm=last.mean(),
        max_first_rear_contact_diff_cm=initial.max(),max_final_diff_cm=last.max(),
        min_pinch_without_support_ms=values('unsupported_pinch_ms').min(),
        peak_rise_mean_mm=values('peak_rise_mm').mean(),min_tilt_deg=values('turn_deg').min(),max_tilt_deg=values('turn_deg').max(),
        min_flight_ms=values('max_air_ms').min(),max_flight_ms=values('max_air_ms').max(),max_final_speed_mps=values('final_speed_mps').max(),
        final_nz_negative=(values('final_nz')<0).sum().item(),
        camera_frames_equal=len(pose["C"]),mean_spot_loss_incl_water_pct=values('model_removal_with_rinse_pct').mean(),
        direct_hand_collision_ms=(z[:,6]>1.).sum()/1.8,hand_sponge_interference_ms=(z[:,7]>1.).sum()/1.8,hand_fixture_collision_ms=(z[:,8]>1.).sum()/1.8,
        note="Distances refer to rough manual estimates of first landing on synthetic basin coordinates. Resting centres include later collisions. The reference has no measured depth.")
    print(json.dumps(stats,indent=1));(root/'comparison.json').write_text(json.dumps(stats,indent=1))
if __name__=='__main__':compare(Path(sys.argv[1]))
