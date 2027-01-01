"""Create silent local videos and verify the frame count and time base after decoding."""
from pathlib import Path
from fractions import Fraction
import numpy as np
import cv2,hashlib,json,sys,os,re,subprocess
cv2.setNumThreads(1)
FF=os.environ.get('FFMPEG','ffmpeg')
BASE=[FF,'-y','-nostdin','-hide_banner','-v','error','-threads','4']
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()
def write_opts(dst,fps,frames,crf):
    return ['-sn','-dn','-an','-vsync','0','-frames:v',str(frames),'-map_metadata','-1',
            '-threads','10','-c:v','libx264','-preset','medium','-crf',str(crf),'-pix_fmt','yuv420p',
            '-keyint_min','1','-g',str(max(10,fps//2)),'-movflags','+faststart',str(dst)]
def probe(path,frames,fps,size):
    s=subprocess.run([FF,'-nostdin','-hide_banner','-loglevel','info','-threads','4','-i',str(path),'-vf','showinfo','-f','null','-'],
        check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True).stderr
    meta=s.split('Stream mapping:')[0]
    assert meta.count('Video:')==1 and 'Audio:' not in meta and 'Video: h264' in meta and 'yuv420p' in meta
    assert f'{size[0]}x{size[1]}' in meta,meta
    time=Fraction(re.search(r'config in time_base:\s*([0-9]+/[0-9]+)',s).group(1))
    pts=[int(v) for v in re.findall(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',s)]
    assert len(pts)==frames and all(fps*time*t==i for i,t in enumerate(pts)),(path,len(pts),pts[:5])
    data=path.read_bytes()
    assert data.index(b'moov')<data.index(b'mdat')
    report=dict(file=path.name,width=size[0],height=size[1],frames=frames,fps=fps,seconds=frames/fps,
        codec='H.264',audio=False,pts='k/fps',bytes=path.stat().st_size,sha256=sha(path))
    path.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
    return report
def encode_raw(dest,size,fps,n,frames,crf=15):
    with subprocess.Popen(BASE+['-f','rawvideo','-pix_fmt','bgr24','-s','%dx%d'%size,'-framerate',str(fps),'-i','pipe:0']+
            write_opts(dest,fps,n,crf),stdin=subprocess.PIPE) as process:
        count=0
        for a in frames:
            assert a.dtype==np.uint8 and a.shape==(size[1],size[0],3),(a.dtype,a.shape)
            process.stdin.write(a.tobytes())
            count+=1
        process.stdin.close()
        assert count==n and process.wait()==0
    return probe(dest,n,fps,size)
def sequence(root,src,name,w,h,n=150,fps=60,crf=14):
    folder=root/src
    assert sorted(p.name for p in folder.glob('*.png'))==[f'{k:04d}.png' for k in range(n)]
    out=root/'publish';out.mkdir(exist_ok=True)
    dst=out/(name+'.mp4')
    subprocess.run(BASE+['-framerate',str(fps),'-start_number','0','-i',str(folder/'%04d.png')]+write_opts(dst,fps,n,crf),check=True)
    return probe(dst,n,fps,(w,h))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    sequence(root, "phone", "dishwashing", 1080, 1920, 350, 30)
    sequence(root, "side", "hands", 1024, 576, 350, 30)
