"""Show the same simulated grip and scrub through two cameras at 1/10 speed."""
from contact_panel import face
from contact_video import encode_raw,cv2,np,json,sys,Path,sha
from PIL import Image,ImageDraw
import math
def movie(t):
    root=t/'first'
    evidence=json.loads((t/'detail_check.json').read_text())
    a=np.load(root/'trace.npz')
    steps=a['steps'];pad=a['press'];grip=a['pinch'];release=int(a['release'])
    role=a['lift'];free=a['free']
    n=len(steps);assert n==180 and np.all(np.diff(steps)==6)
    first_lift=steps[np.where(role)[0][0]]
    raw=np.load(t/'contacts.npz')['dish']
    left=raw[steps[0]:steps[-1]+6,0,1].reshape(n,6).max(1)
    assert np.all(left+1.e-8>=grip) and left[steps>=release].max()<1.e-6
    hit=json.loads((t/'audit.json').read_text())['plates'][0]['air_to_step']
    cams=[root/'rim',root/'hands']
    for p in cams:assert sorted(f.name for f in p.glob('*.png'))==[f'{k:04d}.png' for k in range(n)]
    W,H=1536,732
    base=Image.new('RGB',(W,H),'#0e1a1e')
    fg='#f5f5ef';muted='#b1c6c7';jade='#73f0ca';gold='#ffcb70';grid='#33454b'
    def label(d,x,y,s,z=20,color=fg,b=False,mono=False,anchor='lm'):
        d.text((x,y),s,fill=color,font=face(z,b,mono),anchor=anchor)
    d=ImageDraw.Draw(base)
    label(d,27,30,'LEFT HAND',20,jade,True)
    label(d,186,30,'Rim pickup with a passive thumb pick',21,fg)
    label(d,795,30,'RIGHT HAND',20,gold,True)
    label(d,966,30,'Sponge contact',21,fg)
    label(d,W-25,30,'1/10 speed',20,muted,False,True,'rm')
    label(d,27,529,'Plate 01',30,fg,True)
    label(d,W-28,529,'300 samples/s   /   Peak force every 3.33 ms',19,muted,False,True,'rm')
    d.line((26,562,W-26,562),fill=grid,width=2)
    for y,labeltext,color in [(598,'Left hand total',fg),(644,'Opposed pinch',jade),(690,'Scrub',gold)]:
        label(d,28,y,labeltext,21,color,True)
    lo=402;hi=W-32
    scale=math.ceil(max(pad.max(),grip.max())/5)*5
    def xx(i):return lo+round((hi-lo)*i/(n-1))
    def yy(f):return 678-round(87*f/scale)
    for y in [591,635,678]:d.line((lo,y,hi,y),fill=grid)
    for sig,col in [(pad,gold),(grip,jade)]:d.line([(xx(i),yy(y)) for i,y in enumerate(sig)],fill=col,width=3)
    label(d,hi,583,f'{scale} N',15,muted,False,True,'rm')
    cut=xx((release-steps[0])/6)
    d.line((cut,580,cut,687),fill=muted,width=2)
    label(d,cut,705,'Release',17,fg,False,False,'mm')
    for k,anchor in [(0,'lm'),(n-1,'rm')]:
        label(d,xx(k),705,f'{(steps[k]-release)/1.8:+.0f} ms',16,muted,False,True,anchor)
    def stream():
        for i,k in enumerate(steps):
            frame=base.copy();d=ImageDraw.Draw(frame)
            for v,p in enumerate(cams):
                with Image.open(p/f'{i:04}.png') as im:
                    assert im.size==(768,432)
                    frame.paste(im,(768*v,60))
            d.line((767,60,767,491),fill='#0e1a1e',width=3)
            if k>=hit:phase='After first impact'
            elif k>=release and free[i]:phase='Free flight'
            elif k<=release<k+6:phase='Release'
            elif role[i]:phase='Unsupported grip'
            elif grip[i]>.1:phase='Pinching the rim'
            elif pad[i]>.1:phase='Scrubbing'
            elif left[i]>.001:phase='Rim contact'
            elif k<first_lift:phase='Approach'
            else:phase='Separating'
            label(d,213,529,phase,27,jade,True)
            label(d,729,529,f'{(k-release)/1.8:+6.1f} ms',23,muted,False,True,'mm')
            for y,val,color in [(598,left[i],fg),(644,grip[i],jade),(690,pad[i],gold)]:
                label(d,336,y,f'{val:4.1f} N',24,color,False,True,'rm')
            x=xx(i);d.line((x,582,x,684),fill=fg,width=2)
            for sig,col in [(pad,gold),(grip,jade)]:
                y=yy(sig[i]);d.ellipse((x-5,y-5,x+5,y+5),fill=col)
            yield np.asarray(frame)[:,:,::-1].copy()
    dest=t/'publish/first-grip.mp4'
    encode_raw(dest,(W,H),30,n,stream(),crf=14)
    capture=cv2.VideoCapture(str(dest));errors=[]
    for i in range(n):
        ok,img=capture.read();assert ok
        for k,p in enumerate(cams):
            errors.append(cv2.absdiff(img[60:492,768*k+5:768*(k+1)-5],cv2.imread(str(p/f'{i:04}.png'))[:,5:-5]).mean())
    assert not capture.read()[0] and max(errors)<6
    capture.release()
    evidence.update(video_sha256=sha(dest),max_frame_mae_8bit=max(errors),cameras=['rim','hands'])
    (t/'detail_check.json').write_text(json.dumps(evidence,indent=2))
    print(evidence)
if __name__=='__main__':movie(Path(sys.argv[1]))
