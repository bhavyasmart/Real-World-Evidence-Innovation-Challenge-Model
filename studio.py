"""Single-operator WSL/Linux workstation service."""
import json,os,sys,threading,signal,subprocess,secrets,re,time
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
os.umask(0o077)
jobs=ROOT/'runs'/'studio'
jobs.mkdir(parents=True,exist_ok=True)
token=secrets.token_hex(24)
lock=threading.Lock()
active={}
def save(d,m):
    t=d/'state.tmp'
    t.write_text(json.dumps(m)); t.replace(d/'state.json')
def records():
    rows=[]
    for f in sorted(jobs.glob('*/state.json'),reverse=True):
        m=json.loads(f.read_text())
        if m['state']=='Running' and m['id'] not in active:m['state']='Interrupted'
        rows.append(m)
    return rows
def result(d,m):
    if m['mode']=='GPU':return ROOT/'runs'/m['id']
    return d/'results'/m['study']
def monitor(d,m,p):
    code=p.wait()
    with lock:
        m['state']='Cancelled' if m.get('cancel') else ('Complete' if code==0 and (result(d,m)/'metrics.json').exists() else 'Failed')
        m['exit']=code
        save(d,m);active.pop(m['id'],None)
def start(q):
    study=q['study'];mode=q['mode']
    if study not in ['kidney','cancer','pediatrics'] or mode not in ['Public','GPU','CSV']:raise ValueError('Invalid study or mode')
    if mode=='GPU' and study=='pediatrics':raise ValueError('Pediatric data use the diagnostic pipeline')
    n=int(q.get('n',500));epochs=int(q.get('epochs',5))
    if not 100<=n<=10000 or not 1<=epochs<=200:raise ValueError('Invalid training settings')
    if mode=='CSV' and not str(q.get('csv','')).strip():raise ValueError('Select a CSV')
    with lock:
        if active:raise ValueError('Wait for the current run or stop it first')
        uid=time.strftime('%Y%m%d-%H%M%S')+'-'+secrets.token_hex(4)
        d=jobs/uid;d.mkdir()
        m=dict(id=uid,study=study,mode=mode,state='Running',epochs=epochs,n=n)
        cmd=[sys.executable,'scripts/public_benchmarks.py','--study',study,'--out',str(d/'results')]
        if mode=='CSV':
            (d/'input.csv').write_text(q['csv'],encoding='utf8')
            cmd=[sys.executable,'scripts/train_csv.py',study,str(d)]
        if mode=='GPU':cmd=['bash','scripts/run_v3_demo.sh',study,uid]
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),PYTHONUNBUFFERED='1',N_PER_SITE=str(n),EPOCHS=str(epochs),PATH=str(Path(sys.executable).parent)+':'+os.environ['PATH'])
        with (d/'run.log').open('w') as log:
            print('Starting',study,mode,flush=True,file=log)
            p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(d,m);active[uid]=(m,p)
        threading.Thread(target=monitor,args=(d,m,p),daemon=True).start()
        return m
class Handler(BaseHTTPRequestHandler):
    def send(self,obj,status=200,mime='application/json'):
        b=obj if isinstance(obj,bytes) else json.dumps(obj).encode()
        self.send_response(status)
        for k,v in [('Content-Type',mime),('Content-Length',str(len(b))),('Cache-Control','no-store'),('X-Frame-Options','DENY'),('X-Content-Type-Options','nosniff'),('Content-Security-Policy',"default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'")]:self.send_header(k,v)
        self.end_headers();self.wfile.write(b)
    def valid(self):
        return self.headers.get('Host') in ['localhost:8501','127.0.0.1:8501']
    def do_GET(self):
        if not self.valid():return self.send({},403)
        if self.path=='/':return self.send(Path('studio.html').read_bytes().replace(b'__TOKEN__',token.encode()),200,'text/html; charset=utf-8')
        if self.path=='/api/jobs':return self.send(records())
        match=re.fullmatch(r'/api/([0-9a-f-]{24})/(log|report|metrics|model)',self.path)
        if match:
            uid,kind=match.groups();d=jobs/uid
            if (d/'state.json').is_file():
                m=json.loads((d/'state.json').read_text());r=result(d,m)
                if kind=='log':
                    with (d/'run.log').open('rb') as f:
                        f.seek(max(0,os.fstat(f.fileno()).st_size-6000))
                        return self.send({'log':f.read().decode(errors='replace')})
                if m['state']=='Complete':
                    if kind=='report':return self.send((r/'dashboard/index.html').read_bytes(),200,'text/html; charset=utf-8')
                    if kind=='metrics':return self.send((r/'metrics.json').read_bytes())
                    if kind=='model' and m['mode']!='GPU':return self.send((r/'artifact.json').read_bytes())
        self.send({},404)
    def do_POST(self):
        if not self.valid() or self.headers.get('X-Studio')!=token:return self.send({},403)
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=16000000:raise ValueError('Upload must fit within 16 MB')
            q=json.loads(self.rfile.read(size))
            if self.path=='/api/start':return self.send(start(q),202)
            if self.path=='/api/stop':
                with lock:
                    m,p=active[q['id']]
                    if p.poll() is None:
                        m['cancel']=True;os.killpg(p.pid,signal.SIGTERM)
                return self.send({'stopping':True})
            self.send({},404)
        except (ValueError,KeyError,TypeError,OSError) as e:self.send({'error':str(e)},400)
if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',8501),Handler)
    print('Open http://localhost:8501',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:
        with lock:
            for m,p in active.values():
                if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
