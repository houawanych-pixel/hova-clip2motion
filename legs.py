"""Leg cleanup: takes out the single-camera knee bias, finds planted feet and pins them to the floor."""
import numpy as np
D=np.degrees
unit=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-9)
def euler_yxz(R):
    x=np.arcsin(np.clip(-R[...,1,2],-1,1));return D(np.arctan2(R[...,0,2],R[...,2,2])),D(x),D(np.arctan2(R[...,1,0],R[...,1,1]))
def between(a,b):
    """Smallest rotation taking direction a to b."""
    a=unit(a);b=unit(b);v=np.cross(a,b);c=float(a@b)
    if c<-.9999:return np.eye(3)
    K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]);return np.eye(3)+K+K@K/(1+c)
def runs(m):
    d=np.diff(np.r_[0,m.astype(int),0]);return list(zip(np.where(d==1)[0],np.where(d==-1)[0]))
def smooth(x,n):
    if n<2:return x
    n|=1;g=np.hanning(n+2)[1:-1];g/=g.sum();p=np.pad(x,[(n//2,n//2)]+[(0,0)]*(x.ndim-1),mode='edge')
    return np.apply_along_axis(lambda c:np.convolve(c,g,'valid'),0,p)
def knee_bias(fl,ev):
    """How bent the tracker thinks the legs are at moments when the picture shows them straight and full length."""
    if ev.size and (ev>.6).sum()>=8:return float(np.clip(np.median(fl[ev>.6]),0,34))
    b=np.percentile(fl,8);return float(np.clip(b,0,22)) if b<34 else 0.
def unbias(fl,b):
    """Bias goes to about 3 degrees; bends past 80 degrees are kept as they are."""
    if b<=4:return fl
    hi=80.;s=np.clip((fl-b)/(hi-b),0,1);low=3*np.clip(fl/b,0,1)
    return np.where(fl>=hi,fl,np.where(fl<=b,low,3+(hi-3)*(s+(s*(1-s)**2)*((hi-b)/(hi-3)-1))))
def clean(J,M,fps,track,size,parts=None):
    """J: [name,parent,offset,channels]; M: BVH rows (row 0 = rest pose); track: per-frame (world,raw,hands) or None.
    Returns new rows and joint positions."""
    ix={j[0]:i for i,j in enumerate(J) if j[0]!='Site'};ends={j[1]:i for i,j in enumerate(J) if j[0]=='Site'}
    col={};k=0
    for i,j in enumerate(J):col[i]=k;k+=len(j[3])
    from engine import rot
    T=len(M);n=len(J);G=np.zeros((T,n,3,3));P=np.zeros((T,n,3))
    def fk(t):
        for i,(nm,p,o,ch) in enumerate(J):
            r=np.eye(3);o=o.copy();q=col[i]
            for a,c in enumerate(ch):
                if 'pos' in c:o['XYZ'.index(c[0])]=M[t,q+a]
                else:r=r@rot(c[0],M[t,q+a])
            G[t,i]=r if p<0 else G[t,p]@r;P[t,i]=o if p<0 else P[t,p]+G[t,p]@o
    for t in range(T):fk(t)
    rest=P[0].copy();floor0=rest[:,1].min();ht=np.ptp(rest[:,1]);W,H=size;F=T-1
    legs=[]
    for s,(h,kn,an,he,to) in dict(left=(23,25,27,29,31),right=(24,26,28,30,32)).items():
        a,b,c,d=[ix[s+x] for x in('UpperLeg','LowerLeg','Foot','Toes')];chain=[c,d]+([ends[d]] if d in ends else [])
        L1=np.linalg.norm(J[b][2]);L2=np.linalg.norm(J[c][2])
        u=unit(P[1:,b]-P[1:,a]);v=unit(P[1:,c]-P[1:,b]);fl=D(np.arccos(np.clip((u*v).sum(1),-1,1)))
        legs.append(dict(a=a,b=b,c=c,d=d,chain=chain,L1=L1,L2=L2,fl=fl,lm=(h,kn,an,he,to)))
    # planted = the foot holds still in the picture, and is the low foot (not a leg held up in the air)
    px=np.full((F,33,2),np.nan)
    for t,f in enumerate(track[:F]):
        if f is not None:px[t]=np.asarray(f[1])[:,:2]*[W,H]
    ok=~np.isnan(px[:,0,0])
    for i in range(33):
        for c in(0,1):
            if ok.sum()>1:px[:,i,c]=np.interp(np.arange(F),np.where(ok)[0],px[ok,i,c])
    scale=np.maximum(np.linalg.norm(px[:,11]-px[:,23],axis=1)+np.linalg.norm(px[:,12]-px[:,24],axis=1),1)/2*1.6
    scale=smooth(np.maximum(scale,np.median(scale)*.5),int(fps*.5))
    sp=np.stack([smooth(px[:,i],max(3,int(fps*.1))) for i in range(33)],1);ref=[]
    for l in legs:
        h,kn,an=l['lm'][:3];u=sp[:,kn]-sp[:,h];v=sp[:,an]-sp[:,kn]
        l['bend2']=D(np.arccos(np.clip((unit(u)*unit(v)).sum(1),-1,1)));l['len2']=np.linalg.norm(sp[:,an]-sp[:,h],axis=1)/scale;ref.append(l['len2'])
    full=np.percentile(np.concatenate(ref),88)
    for l in legs:l['ev']=smooth(np.clip((22-l['bend2'])/12,0,1)*np.clip((l['len2']/full-.8)/.12,0,1),max(3,int(fps*.17)))
    B=knee_bias(np.r_[legs[0]['fl'],legs[1]['fl']],np.r_[legs[0]['ev'],legs[1]['ev']])
    for l in legs:
        l['u']=unit(smooth(P[1:,l['c']]-P[1:,l['a']],max(3,int(fps*.1))));nf=smooth(np.maximum(unbias(l['fl'],B)*(1-.5*l['ev']),4),max(3,int(fps*.17)))
        l['nf']=nf
        l['dist']=np.sqrt(l['L1']**2+l['L2']**2+2*l['L1']*l['L2']*np.cos(np.radians(nf)))
        l['pole']=smooth(P[1:,l['b']]-P[1:,l['a']],max(3,int(fps*.1)));l['ank']=P[1:,l['a']]+l['u']*l['dist'][:,None]
        l['foot']=G[1:,l['c']].copy();q=smooth(px[:,l['lm'][2:]].mean(1),max(3,int(fps*.1)))
        l['v']=np.linalg.norm(np.gradient(q,axis=0),axis=1)*fps/scale
        l['sole']=np.array([min((P[t+1,i]-P[t+1,l['c']])[1] for i in l['chain']) for t in range(F)])
    soles=np.array([l['ank'][:,1]+l['sole'] for l in legs]);lowest=soles.min(0);mind=max(3,int(fps*.12))
    for k,l in enumerate(legs):
        near=soles[k]-lowest<.07*ht;m=(l['v']<.32)&near;s=(l['v']<.6)&near;m2=np.zeros(F,bool)
        for x,y in runs(s):
            if m[x:y].any():m2[x:y]=True
        m2&=ok
        for x,y in runs(~m2):
            if y-x<=max(1,int(fps*.05)) and x>0 and y<F:m2[x:y]=True
        for x,y in runs(m2):
            if y-x<mind:m2[x:y]=False
        l['plant']=m2
        # lay a planted foot flat when it is already nearly flat; keep real tiptoe
        rp=rest[l['d']]-rest[l['c']];rp=np.arctan2(rp[1],np.hypot(rp[0],rp[2]));w=smooth(m2.astype(float),int(fps*.15));l['w']=w
        for t in range(F):
            if w[t]<.01:continue
            q=l['foot'][t]@J[l['d']][2];pit=np.arctan2(q[1],np.hypot(q[0],q[2]));e=D(rp-pit);amt=w[t]*np.clip((42-abs(e))/17,0,1)
            ax=np.cross(q,[0,1,0]);sn=np.linalg.norm(ax)
            if sn<1e-6:continue
            ax/=sn;an=np.radians(e)*amt;K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]])
            l['foot'][t]=(np.eye(3)+np.sin(an)*K+(1-np.cos(an))*K@K)@l['foot'][t]
        def sole(t,l=l):
            r=l['foot'][t];p=r@J[l['d']][2];lo=min(0,p[1])
            if len(l['chain'])>2:lo=min(lo,(p+r@J[l['chain'][2]][2])[1])
            return lo
        l['so']=np.array([sole(t) for t in range(F)])
    # height: planted feet decide it; in between, the body's own up and down (jumps) is kept
    any_=legs[0]['plant']|legs[1]['plant'];sy=np.array([l['ank'][:,1]+l['so'] for l in legs]);t_=np.arange(F)
    low=np.where(np.array([l['plant'] for l in legs]),sy,np.inf).min(0)
    if any_.sum()>2:off=np.interp(t_,t_[any_],-low[any_])
    else:
        m=sy.min(0);r=max(3,int(fps*.4));p=np.pad(m,r,mode='edge');off=-np.array([p[j:j+2*r+1].min() for j in range(F)])
    off=smooth(off,int(fps*.12));off=np.maximum(off,smooth(np.maximum(off,-sy.min(0)),max(1,int(fps*.06))))
    # sideways and depth: each plant gets one spot; the body absorbs what both feet agree on
    sh=np.zeros((F,3));sh[:,1]=off;acc=np.zeros((F,2));cnt=np.zeros(F)
    hor=np.zeros((F,2));carry=np.zeros(2);prev=None
    ax=[l['ank'][:,[0,2]] for l in legs]
    vel=np.zeros((F,2))
    for t in range(1,F):
        g=[ax[k][t]-ax[k][t-1] for k,l in enumerate(legs) if l['plant'][t] and l['plant'][t-1]]
        if g:vel[t]=-np.mean(g,0)
    drift=np.cumsum(vel,0);soft=drift-smooth(drift,int(fps*2.5));sh[:,[0,2]]=smooth(soft,max(3,int(fps*.1)))
    calm=smooth(M[1:,:3]+sh,max(3,int(fps*.15)));sh=sh+(calm-M[1:,:3]-sh);root=calm.copy();lock=max(3,int(fps*.17))
    def targets(l,sh):
        """Pinned while planted; easing in and out of the pinned spot around it."""
        ank=l['ank']+sh;num=np.zeros((F,3));den=np.zeros(F)
        for x,y in runs(l['plant']):
            spot=np.median(l['spot'][x:y],0);e=lambda c:np.array([spot[0]-ank[c,0],-l['so'][c]-ank[c,1],spot[1]-ank[c,2]])
            for t in range(max(0,x-lock),min(F,y+lock)):
                k=0 if x<=t<y else (x-t if t<x else t-y+1);q=(.5+.5*np.cos(np.pi*k/(lock+1)))
                if l['plant'][t] and k:continue
                num[t]+=q*e(min(max(t,x),y-1));den[t]+=q
        tg=ank+num/np.maximum(den,1)[:,None];tg[:,1]=np.maximum(tg[:,1],-l['so'])
        # calm the free foot without touching the pinned one
        w=np.clip(smooth((~l['plant']).astype(float),5)*1.6-.3,0,1)[:,None];w[l['plant']]=0
        tg=tg*(1-w)+smooth(tg,max(3,int(fps*.17)))*w;tg[:,1]=np.maximum(tg[:,1],-l['so']);return tg
    for l in legs:l['spot']=(l['ank']+sh)[:,[0,2]];l['tg']=targets(l,sh)
    # hip height follows from the planted legs: high enough that each knee has the bend it should have
    want=np.full((2,F),np.nan)
    for k,l in enumerate(legs):
        hp=P[1:,l['a']]+sh;q=l['tg']-hp;hz=np.hypot(q[:,0],q[:,2]);R=np.minimum(l['dist'],(l['L1']+l['L2'])*.9992)
        v=q[:,1]+np.sqrt(np.maximum(R*R-np.minimum(hz,R*.97)**2,0));want[k]=np.where(l['plant'],v,np.nan)
    any2=~np.isnan(want).all(0);dy=np.zeros(F)
    if any2.sum()>1:
        w2=want[:,any2];lo=np.nanmin(w2,0);hi=np.nanmax(w2,0);dy=np.interp(t_,t_[any2],lo+.15*(hi-lo))
    dy=np.clip(smooth(dy,max(3,int(fps*.2))),-.1*ht,.1*ht);root[:,1]+=dy;sh[:,1]+=dy
    for l in legs:l['tg']=targets(l,sh)
    M=M.copy();M[0,1]-=floor0;M[1:,:3]=root
    for l in legs:
        a,b,c=l['a'],l['b'],l['c'];par=J[a][1];hp=P[1:,a]+sh
        for t in range(F):
            v=l['tg'][t]-hp[t];ds=np.clip(np.linalg.norm(v),abs(l['L1']-l['L2'])*1.05,(l['L1']+l['L2'])*.9995);u=unit(v)
            po=l['pole'][t]-u*(l['pole'][t]@u)
            fw=l['foot'][t]@J[l['d']][2];fw=fw-u*(fw@u);po=unit(po)*min(np.linalg.norm(po)/(.12*l['L1']),1)+unit(fw)*max(0,1-np.linalg.norm(po)/(.12*l['L1']))
            po=unit(po-u*(po@u));ca=np.clip((l['L1']**2+ds*ds-l['L2']**2)/(2*l['L1']*ds),-1,1);kn=hp[t]+l['L1']*(u*ca+po*np.sqrt(1-ca*ca));an=hp[t]+u*ds
            A=between(G[t+1,a]@J[b][2],kn-hp[t])@G[t+1,a];q=A@(G[t+1,a].T@G[t+1,b]);Bm=between(q@J[c][2],an-kn)@q
            for i,R in((a,G[t+1,par].T@A),(b,A.T@Bm),(c,Bm.T@l['foot'][t])):M[t+1,col[i]:col[i]+3]=euler_yxz(R)
    old=P.copy()
    for t in range(T):fk(t)
    info=dict(G=G,rest=P[0].copy(),bias=B,plant=[l['plant'] for l in legs],old=old,legs=[(l['a'],l['b'],l['c'],l['d']) for l in legs],px=px)
    return M,P,info
