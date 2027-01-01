"""The three turns at the sink and the final reach towards the tap. Arm and waist references only."""
from full_select import *
def pause(m,p,j,length=None,loops=None):
    assert j in (6,11,17,18)
    duration=timing(j)[1] if length is None else length
    d=station(m);d.qpos[:69]=p.end
    mj.mj_kinematics(m,d)
    wL,ML=wpose(d,'left');wR,MR=wpose(d,'right')
    pad=wR+MR@p.anchor
    kn=[];times=[]
    end=j==18
    if end:
        keys=[(0,0,[0,0,0],[0,0,0],0),(.07,.04,[-.032,.020,.022],[.008,.015,.023],-.006),
              (.19,.125,[-.041,.057,.025],[.058,.088,.042],-.039),
              (.32,.19,[-.046,.09,.043],[.083,.143,.067],-.109),
              (.45,.24,[-.064,.146,.074],[.110,.17,.097],-.145),
              (.56,.29,[-.080,.153,.084],[.134,.166,.12],-.158),
              (.62,.28,[-.089,.151,.071],[.139,.163,.116],-.148),
              (.72,.23,[-.076,.136,.062],[.11,.132,.092],-.12),
              (.85,.35,[-.107,.144,.043],[.04,.18,.102],-.085),
              (1.,.515,[-.121,.159,.064],[.007,.203,.136],-.048)]
    else:
        a={6:.38,11:.28,17:.32}[j]
        keys=[(0,0,[0,0,0],[0,0,0],0),(.067,.04,[-.021,.012,.018],[.004,.009,.012],-.005),
              (.19,.34*a,[-.048,.056,.051],[.027,.033,.018],-.014),
              (.33,.79*a,[-.077,.096,.061],[.072,.071,.010],-.018),
              (.46,.98*a,[-.108,.133,.031],[.076,.092,.007],-.013),
              (.56,a,[-.111,.143,.027],[.044,.061,.006],-.01),
              (.69,.84*a,[-.09,.126,.039],[.058,.050,.002],-.014),
              (.81,.38*a,[-.038,.086,.043],[.076,.048,.004],-.016),
              (.934,.05,[-.016,.019,.018],[.018,.018,.016],-.004),
              (1.,0,[0,0,0],[0,0,0],0)]
    for k,(s,yaw,l,r,pitch) in enumerate(keys):
        q=p.end.copy()
        if k>0 and (s<1 or end):
            q[12:15]+=[yaw,.026*yaw,pitch]
            d.qpos[:69]=q
            TR=rz(yaw*.52)@ry(pitch*1.7)@MR
            if end:
                dests=[None,[.292,-.086,.678],[.253,-.143,.665],[.265,-.136,.655],[.386,-.03,.751],[.432,.085,.833],
                      [.441,.098,.865],[.403,.061,.846],[.398,.092,.868],[.43,.108,.874]]
                if k<4:TR=MR
                target=np.array(dests[k])
                l=np.array(l)+np.array([.057,.021,.124])*min(1.,s/.225)
            else:
                # A short second scrub of the next exposed dish. Only the sponge wrist moves.
                TR=MR
                if j in [11,17]:
                    l=np.array(l)+np.array([.012,-.023,.045 if j==17 else .024])*min(1.,s/.24,(1.-s)/.22)
                r2=[None,[-.042,-.039,.044],[.009,-.002,.034],[.042,.028,.030],
                    [.012,.014,.030],[-.032,-.026,.029],[-.012,-.015,.030],[.032,.013,.030],[-.018,-.026,.039]]
                if j in (11,17):
                    # Decelerate into a shared boundary pose instead of reversing in 45 ms.
                    x1,y1,x2,y2,h1,h2,dz,bend,factor=loops if loops is not None else [0.017747478757675843,0.02927126089533793,0.026229321604620215,0.03694857177825844,0.03995855891855458,0.05550904134649157,0.00268065813442794,0.9561190809872028,0.9069731465324524]
                    r2[1]=[.006*factor,.026*factor,.044+dz]
                    r2[5]=[-.023,-.020,.032+dz*.5]
                    r2[6]=[x1,y1,h1]
                    r2[7]=[x2,y2,h2]
                    r2[8]=[.010,.040,H+PADZ+.0017]
                    for a0 in range(2,6):
                        r2[a0]=[r2[a0][0]*factor,r2[a0][1]*factor,r2[a0][2]+dz]
                    if k==8:s=bend
                target=level(j+1)+np.array(r2[k])
            # Avoid reaching into the rear receiver on the turn or during the final rinse.
            gain=min(1.,s/.32,1. if end else (1.-s)/.32)
            l=np.asarray(l)+np.array([-.023,-.075,.057])*gain
            q[42:49],_ =reach(m,d,'right',target-TR@p.anchor,TR,seed=kn[-1][42:49])
            q[15:22],_ =reach(m,d,'left',wL+np.array(l),rz(.84*yaw)@ML,seed=kn[-1][15:22])
        kn.append(q);times.append(s*duration)
    steps=round(duration/DT)
    t=np.arange(steps)*DT
    qs=CubicSpline(times,kn,bc_type='clamped')(t)
    z=prepare(m,qs,np.tile(p.ff[0],(steps,1)))
    z.anchor=p.anchor
    return z
def level(j):
    return AT-np.array([0.,0.,PITCH*j])
def aim(d,j,c):
    here=d.qpos[69+7*j:72+7*j]
    a,b,h=here-level(j)
    return replace(c,aim_x=float(a),aim_y=float(b),aim_z=float(h))
def motion(m,j,c,gap=False,nohold=False):
    spec=command(j,c,gap)
    if j==18 and c.finish_s:
        n=round(c.finish_s/DT)
        left=round(spec.duration/DT)-n
        assert 0<=left<=240
        spec=replace(spec,duration=n*DT,gap=left*DT+spec.gap)
    return plan(m,spec,center=level(j),next_center=level(j+1),nohold=nohold)
def program(m,j,c,nohold=False):
    p=motion(m,j,c,True,nohold)
    if j in [6,11,17]:
        turn=pause(m,p,j)
        for key in ('q','ff','v','acc'):getattr(p,key)[-len(turn.q):]=getattr(turn,key)
    return p
