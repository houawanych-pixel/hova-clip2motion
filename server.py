"""clip2motion: runs only on this computer. Open http://localhost:8790"""
import json,os,re,shutil,sys,threading,time,traceback,uuid,webbrowser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
HERE=os.path.dirname(os.path.abspath(__file__));DATA=os.path.join(HERE,'clips');os.makedirs(DATA,exist_ok=True)
import engine
PORT=int(os.environ.get('PORT',8790));JOBS={};LOCK=threading.Lock()
def forget(d):
    """Delete the recording and keep the motion files. Retries because Windows locks a file that is still playing."""
    left=[]
    for _ in range(20):
        left=[p for p in(os.path.join(d,'clip.mp4'),os.path.join(d,'source')) if os.path.exists(p)]
        for p in left:
            try:os.remove(p)
            except OSError:pass
        left=[p for p in left if os.path.exists(p)]
        if not left:break
        time.sleep(.25)
    if not left and os.path.isdir(d) and not os.listdir(d):os.rmdir(d)
    return not left
def run(job,o):
    d=os.path.join(DATA,job);J=JOBS[job]
    try:
        with LOCK:
            for f in os.listdir(d):
                if f.startswith('person'):os.remove(os.path.join(d,f))
            r=engine.capture(os.path.join(d,'clip.mp4'),d,o['boxes'],o['start'],o['end'],o['slow'],lambda f,t:J.update(progress=f,text=t))
        J.update(result=r,state='done',progress=1)
    except Exception as e:traceback.print_exc();J.update(state='error',text=str(e))
class S(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(s,*a):pass
    def out(s,o,code=200):
        b=json.dumps(o).encode();s.send_response(code);s.send_header('Content-Type','application/json');s.send_header('Content-Length',str(len(b)));s.end_headers();s.wfile.write(b)
    def ok(s):return s.headers.get('Host','').split(':')[0] in('localhost','127.0.0.1')
    def file(s,p,t,name=None):
        if not os.path.isfile(p):return s.out({'error':'not found'},404)
        n=os.path.getsize(p);a,b=0,n-1;m=re.match(r'bytes=(\d*)-(\d*)$',s.headers.get('Range',''))
        if m and (m[1] or m[2]):
            if m[1]:a=int(m[1]);b=min(int(m[2] or b),n-1)
            else:a=max(0,n-int(m[2]))
            if a>b:return s.out({'error':'range'},416)
            s.send_response(206);s.send_header('Content-Range',f'bytes {a}-{b}/{n}')
        else:s.send_response(200)
        s.send_header('Content-Type',t);s.send_header('Accept-Ranges','bytes');s.send_header('Content-Length',str(b-a+1));s.send_header('Cache-Control','no-store')
        if name:s.send_header('Content-Disposition',f'attachment; filename="{name}"')
        s.end_headers()
        with open(p,'rb') as f:
            f.seek(a);left=b-a+1
            while left:
                c=f.read(min(1<<18,left))
                if not c:break
                try:s.wfile.write(c)
                except OSError:return
                left-=len(c)
    def do_GET(s):
        if not s.ok():return s.out({},403)
        p=s.path.split('?')[0]
        if p=='/':return s.file(os.path.join(HERE,'index.html'),'text/html; charset=utf-8')
        m=re.match(r'/clip/([0-9a-f]{12})/(video|status|person\d+\.(?:bvh|fbx))$',p)
        if not m:return s.out({'error':'not found'},404)
        d=os.path.join(DATA,m[1])
        if m[2]=='video':return s.file(os.path.join(d,'clip.mp4'),'video/mp4','clip-'+m[1][:4]+'.mp4' if s.path.endswith('?save') else None)
        if m[2]=='status':return s.out(JOBS.get(m[1],{'state':'error','text':'Clip not found'}))
        s.file(os.path.join(d,m[2]),'application/octet-stream','clip-'+m[1][:4]+'-'+m[2])
    def do_POST(s):
        if not s.ok() or s.headers.get('X-Clip2motion')!='1':s.close_connection=True;return s.out({},403)
        n=int(s.headers.get('Content-Length',0))
        if s.path=='/clip':
            j=uuid.uuid4().hex[:12];d=os.path.join(DATA,j);os.makedirs(d);src=os.path.join(d,'source')
            with open(src,'wb') as f:
                while n:
                    c=s.rfile.read(min(1<<18,n))
                    if not c:break
                    f.write(c);n-=len(c)
            c=s.headers.get('X-Crop');crop=[float(v) for v in c.split(',')] if c and re.fullmatch(r'[\d.]+(,[\d.]+){3}',c) else None
            try:i=engine.normalize(src,os.path.join(d,'clip.mp4'),crop)
            except Exception as e:shutil.rmtree(d,ignore_errors=True);return s.out({'error':str(e) if isinstance(e,RuntimeError) else 'That file could not be read as a video.'},400)
            os.remove(src);JOBS[j]=dict(state='ready');return s.out(dict(id=j,**i))
        body=s.rfile.read(n);m=re.match(r'/clip/([0-9a-f]{12})/forget$',s.path)
        if m:
            if JOBS.get(m[1],{}).get('state')=='working':return s.out({'error':'Still capturing'},409)
            return s.out({}) if forget(os.path.join(DATA,m[1])) else s.out({'error':'The recording could not be deleted yet. It will be deleted the next time the tool starts.'},500)
        m=re.match(r'/clip/([0-9a-f]{12})/capture$',s.path)
        if not m or m[1] not in JOBS:return s.out({'error':'Clip not found'},404)
        o=json.loads(body);o=dict(boxes=[[float(v) for v in b] for b in o['boxes']][:4],start=float(o['start']),end=float(o['end']),slow=int(o.get('slow',1)) if o.get('slow') in(1,2,4) else 1)
        if JOBS[m[1]]['state']=='working':return s.out({'error':'Already capturing'},409)
        JOBS[m[1]]=dict(state='working',progress=0,text='Starting');threading.Thread(target=run,args=(m[1],o),daemon=True).start();s.out({})
if __name__=='__main__':
    for j in os.listdir(DATA):
        if re.fullmatch(r'[0-9a-f]{12}',j):forget(os.path.join(DATA,j))
    srv=ThreadingHTTPServer(('127.0.0.1',PORT),S);print(f'Hova clip2motion is running: http://localhost:{PORT}\nKeep this window open. Close it to stop.')
    if '--no-open' not in sys.argv:threading.Timer(1,lambda:webbrowser.open(f'http://localhost:{PORT}')).start()
    srv.serve_forever()
