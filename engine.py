"""clip2motion engine: video + one box per person -> BVH + FBX per person.
Built on Mocapy (MIT) and Google MediaPipe (Apache 2.0)."""
import glob,os,shutil,subprocess,sys
import cv2,numpy as np,mediapipe as mp,imageio_ffmpeg
from mocapy.detect.mediapipe_detect import Detector
from mocapy.pipeline import landmarks_to_bvh
FF=imageio_ffmpeg.get_ffmpeg_exe()
arr=lambda L:np.array([[p.x,p.y,p.z] for p in L.landmark],float)

def normalize(src,dst,crop=None):
    """Any upload or screen recording -> steady 30 fps mp4, at most 1280 px."""
    c=''
    if crop:
        x,y,w,h=[min(1,max(0,v)) for v in crop];w=max(.02,min(w,1-x));h=max(.02,min(h,1-y));c=f"crop=iw*{w:.5f}:ih*{h:.5f}:iw*{x:.5f}:ih*{y:.5f},"
    r=subprocess.run([FF,'-y','-v','error','-i',src,'-an','-vf',c+"fps=30,scale='trunc(iw*min(1,1280/max(iw,ih))/2)*2':'trunc(ih*min(1,1280/max(iw,ih))/2)*2'",
        '-c:v','libx264','-preset','veryfast','-crf','20','-g','15','-pix_fmt','yuv420p','-movflags','+faststart',dst],capture_output=True,text=True)
    if r.returncode or not os.path.getsize(dst):raise RuntimeError('That file could not be read as a video.')
    c=cv2.VideoCapture(dst);n=int(c.get(7));w=int(c.get(3));h=int(c.get(4));c.release()
    if n<2:raise RuntimeError('That clip is empty or too short.')
    return dict(frames=n,w=w,h=h,duration=n/30)

class Person:
    def __init__(s,box,W,H):
        s.box=box;s.W=W;s.H=H;s.prep=Detector.for_processing();s.f=[]
        s.h=mp.solutions.holistic.Holistic(model_complexity=1,smooth_landmarks=False)
    def step(s,rgb,ts):
        W,H=s.W,s.H
        if s.box:
            x,y,w,h=s.box;x0=int(max(0,x));y0=int(max(0,y));x1=int(min(W,x+w));y1=int(min(H,y+h))
        else:x0,y0,x1,y1=0,0,W,H
        cw,ch=x1-x0,y1-y0
        r=s.h.process(np.ascontiguousarray(rgb[y0:y1,x0:x1])) if cw>31 and ch>31 else None
        if r is None or not r.pose_landmarks:s.f.append(None);return
        raw=arr(r.pose_landmarks);raw[:,0]=(raw[:,0]*cw+x0)/W;raw[:,1]=(raw[:,1]*ch+y0)/H;raw[:,2]*=cw/W
        vis=np.array([p.visibility for p in r.pose_landmarks.landmark])
        _,wo=s.prep.filter_pose(raw,arr(r.pose_world_landmarks),vis,ts,W,H)
        hands={}
        for n,L in(('Left',r.left_hand_landmarks),('Right',r.right_hand_landmarks)):
            if L:
                q=s.prep._prep_hand(arr(L),n,ts);q[:,0]=(q[:,0]*cw+x0)/W;q[:,1]=(q[:,1]*ch+y0)/H;q[:,2]*=cw/W;hands[n]=q.tolist()
        s.f.append((wo,raw,hands))
        if s.box:
            p=raw[:,:2]*[W,H];lo,hi=p.min(0),p.max(0);m=.22*max(hi-lo)
            s.box=list(.6*np.array(s.box)+.4*np.array([lo[0]-m,lo[1]-m,hi[0]-lo[0]+2*m,hi[1]-lo[1]+2*m]))

def level(fr):
    """Undo a constant forward/back lean caused by the camera angle."""
    v=np.array([(f[0][11]+f[0][12]-f[0][27]-f[0][28])/2 for f in fr if f])
    t=np.clip(np.median(np.arctan2(v[:,2],-v[:,1])),-.45,.45);c,s=np.cos(t),np.sin(t)
    R=np.array([[1,0,0],[0,c,-s],[0,s,c]])
    return R.T if abs((R@[0,-c,s])[2])>1e-6 else R

def rot(ax,d):
    d=np.radians(d);c,s=np.cos(d),np.sin(d)
    return np.array({'X':[[1,0,0],[0,c,-s],[0,s,c]],'Y':[[c,0,s],[0,1,0],[-s,0,c]],'Z':[[c,-s,0],[s,c,0],[0,0,1]]}[ax])

def finish(txt,fps):
    """Keep feet on the floor (short jumps survive); also return joint positions for the viewer."""
    L=txt.splitlines();m=next(i for i,l in enumerate(L) if l.startswith('MOTION'));J=[];st=[]
    for l in L[:m]:
        t=l.split()
        if not t:continue
        if t[0] in('ROOT','JOINT','End'):J.append([t[1],st[-1] if st else -1,None,[]]);cur=len(J)-1
        elif t[0]=='{':st.append(cur)
        elif t[0]=='}':st.pop()
        elif t[0]=='OFFSET':J[st[-1]][2]=np.array(t[1:],float)
        elif t[0]=='CHANNELS':J[st[-1]][3]=t[2:]
    M=np.array([l.split() for l in L[m+3:] if l.strip()],float);P=[]
    for row in M:
        k=0;Wd=[];pos=[]
        for n,p,o,ch in J:
            r=np.eye(3);o=o.copy()
            for c in ch:
                if 'pos' in c:o['XYZ'.index(c[0])]=row[k]
                else:r=r@rot(c[0],row[k])
                k+=1
            if p<0:Wd.append(r);pos.append(o)
            else:Wd.append(Wd[p]@r);pos.append(pos[p]+Wd[p]@o)
        P.append(pos)
    P=np.array(P);low=P[:,:,1].min(1);d=low[1:];n=max(3,int(fps*.4));pad=np.pad(d,n,mode='edge')
    base=np.array([pad[j:j+2*n+1].min() for j in range(len(d))])
    g=np.hanning(2*(n//2)+3)[1:-1];g/=g.sum();base=np.convolve(np.pad(base,len(g)//2,mode='edge'),g,'valid')
    M[0,1]-=low[0];M[1:,1]-=base;P[0,:,1]-=low[0];P[1:,:,1]-=base[:,None]
    L[m+2]=f'Frame Time: {1/fps:.8f}'
    return '\n'.join(L[:m+3]+[' '.join(f'{v:.5f}' for v in r) for r in M])+'\n',dict(
        names=[j[0] for j in J],parents=[j[1] for j in J],height=float(np.ptp(P[0,:,1])),frames=np.round(P[1:],2).tolist())

FBX='''
import bpy,sys
a,b,f=sys.argv[-3:];f=float(f)
bpy.ops.wm.read_factory_settings(use_empty=True)
import addon_utils
for m in ("io_anim_bvh","io_scene_fbx"):addon_utils.enable(m)
s=bpy.context.scene;s.render.fps=round(f);s.render.fps_base=round(f)/f
bpy.ops.import_anim.bvh(filepath=a,global_scale=.1,update_scene_duration=True)
bpy.ops.export_scene.fbx(filepath=b,add_leaf_bones=False,bake_anim=True,bake_anim_use_all_actions=False,bake_anim_use_nla_strips=False,bake_anim_simplify_factor=0)
'''
def blender_cmd():
    e=os.environ.get('CLIP2MOTION_BPY_PYTHON')
    if e:return [e,'SCRIPT']
    b=shutil.which('blender') or next(iter(sorted(glob.glob(r'C:\Program Files\Blender Foundation\*\blender.exe'),reverse=True)),None)
    return [b,'-b','--factory-startup','--python','SCRIPT','--'] if b else None
def to_fbx(bvh,fps):
    c=blender_cmd()
    if not c:return False
    s=os.path.join(os.path.dirname(bvh),'_fbx.py');open(s,'w').write(FBX);out=bvh[:-3]+'fbx'
    try:subprocess.run([s if x=='SCRIPT' else x for x in c]+[bvh,out,str(fps)],capture_output=True,timeout=300)
    except (OSError,subprocess.TimeoutExpired):pass
    os.remove(s);return os.path.exists(out)

def capture(video,outdir,boxes,start,end,slow=1,progress=lambda f,t:None):
    """boxes: [[x,y,w,h]] as 0..1 fractions of the start frame.
    slow: 2 = the clip plays at half speed, so the motion is sped back up to real time."""
    cap=cv2.VideoCapture(video);fps=cap.get(5) or 30;W=int(cap.get(3));H=int(cap.get(4));N=int(cap.get(7))
    a=max(0,round(start*fps));b=min(N,round(end*fps));P=[Person([x*W,y*H,w*W,h*H],W,H) for x,y,w,h in boxes] or [Person(None,W,H)]
    for i in range(b):
        ok,img=cap.read()
        if not ok:break
        if i<a:continue
        rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        for p in P:p.step(rgb,round((i-a)*1000/(fps*slow)))
        progress((i-a+1)/(b-a)*.9,'Reading the movement')
    cap.release();res=[]
    for n,p in enumerate(P,1):
        progress(.9+.1*(n-1)/len(P),'Building motion files')
        p.h.close();got=sum(f is not None for f in p.f);r=dict(person=n,tracked=got,total=len(p.f),files=[])
        res.append(r)
        if got<2:continue
        R=level(p.f);fr=[];px=[];hd=[]
        for f in p.f:
            if f is None:fr.append(None);px.append(None);hd.append(None);continue
            fr.append([dict(zip('xyz',q)) for q in f[0]@R.T]);px.append([[q[0]*W,q[1]*H,q[2]*W] for q in f[1]]);hd.append(f[2] or None)
        txt,view=finish(landmarks_to_bvh(fr,px,(W,H),None,frames_hands=hd,mirror=True,stabilize_feet=True,grounding=True),fps*slow)
        o=os.path.join(outdir,f'person{n}.bvh');open(o,'w').write(txt);r['view']=view
        r['files']=(['fbx'] if to_fbx(o,fps*slow) else [])+['bvh']
    return dict(people=res,fps=fps,start=a/fps)
