"""Manual regression: upload, observe batch progress, and play analyzed video.

No training. Requires Firefox, the project venv and installed frontend packages.
Example: .venv/bin/python scripts/23_check_batch_playback.py --video path/to/video.webm --label top
"""
import asyncio,base64,json,os,subprocess,sys,time,uuid
from pathlib import Path
import websockets
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--video',type=Path,required=True)
parser.add_argument('--label',default='batch')
parser.add_argument('--replace-video',type=Path,help='Select this video while the first is processing')
parser.add_argument('--replace-at-progress',type=int,default=10)
parser.add_argument('--capture-at',type=float,default=8.,help='Source time for the unpaused playback screenshot')
args=parser.parse_args()
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'/'realtime_debug';OUT.mkdir(parents=True,exist_ok=True)
label=''.join(c for c in args.label if c.isalnum() or c in '_-') or 'playback'
video=args.video.resolve()
if not video.is_file():parser.error('Video does not exist')
Path('/tmp/pickvar_test_server.py').write_text("from backend.app.main import app\nfrom fastapi.middleware.cors import CORSMiddleware\nfrom fastapi.responses import FileResponse\napp.add_middleware(CORSMiddleware,allow_origins=['http://127.0.0.1:5177'],allow_methods=['*'],allow_headers=['*'])\n@app.get('/test-video')\ndef test_video():return FileResponse("+repr(str(video))+",media_type='video/webm')\n")
if args.replace_video:
 replacement=args.replace_video.resolve()
 if not replacement.is_file():parser.error('Replacement video does not exist')
 with Path('/tmp/pickvar_test_server.py').open('a') as server:
  server.write("@app.get('/test-replacement')\ndef replacement_video():return FileResponse("+repr(str(replacement))+",media_type='video/webm')\n")
Path('/tmp/pickvar_browser_vite.mjs').write_text("import original from "+json.dumps(str(ROOT/'frontend/vite.config.js'))+"; export default {...original,root:"+json.dumps(str(ROOT/'frontend'))+",server:{host:'127.0.0.1',port:5177,strictPort:true,fs:{allow:["+json.dumps(str(ROOT))+"]}}};")
profile=Path('/tmp')/('pickvar_browser_'+uuid.uuid4().hex[:8]);profile.mkdir()
profile.joinpath('user.js').write_text('user_pref("browser.shell.checkDefaultBrowser",false);\nuser_pref("browser.startup.homepage","about:blank");\nuser_pref("browser.aboutwelcome.enabled",false);\nuser_pref("datareporting.healthreport.uploadEnabled",false);\nuser_pref("toolkit.telemetry.enabled",false);\nuser_pref("media.autoplay.default",0);\n')
processes=[];logs=[]
def launch(args,name,env=None):
 log=open(OUT/f'{label}_{name}.log','w');logs.append(log)
 p=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=log,env=env);processes.append(p);return p
class Bidi:
 def __init__(self,ws):self.ws=ws;self.seq=0
 async def call(self,method,params):
  self.seq+=1;n=self.seq;await self.ws.send(json.dumps(dict(id=n,method=method,params=params)))
  while True:
   r=json.loads(await asyncio.wait_for(self.ws.recv(),20))
   if r.get('id')!=n:continue
   if r.get('type')=='error':raise RuntimeError(r)
   return r.get('result',r)
 async def evaluate(self,context,expression):
  r=await self.call('script.evaluate',dict(expression=expression,target=dict(context=context),awaitPromise=True))
  if r.get('type')=='exception':raise RuntimeError(r)
  return r.get('result',{}).get('value')
async def run():
 env=dict(os.environ);env['PYTHONPATH']=str(ROOT)+':/tmp';env['VITE_API_BASE']='http://127.0.0.1:8767'
 launch([str(ROOT/'.venv/bin/python'),'-m','uvicorn','pickvar_test_server:app','--app-dir','/tmp','--host','127.0.0.1','--port','8767','--log-level','warning'],'api',env)
 launch(['node',str(ROOT/'frontend/node_modules/vite/bin/vite.js'),'--config','/tmp/pickvar_browser_vite.mjs'],'vite',env)
 import urllib.request
 for _ in range(300):
  try:
   await asyncio.to_thread(urllib.request.urlopen,'http://127.0.0.1:8767/api/health',None,.5);break
  except OSError:await asyncio.sleep(.1)
 launch(['/usr/bin/firefox','--headless','--no-remote','--profile',str(profile),'--remote-debugging-port','9229'],'firefox',env)
 ws=None
 for _ in range(100):
  try:ws=await websockets.connect('ws://127.0.0.1:9229/session',max_size=32*1024*1024,open_timeout=.5);break
  except (OSError,TimeoutError,websockets.exceptions.InvalidHandshake):await asyncio.sleep(.1)
 if ws is None:raise RuntimeError('Firefox BiDi did not start')
 try:
  b=Bidi(ws);await b.call('session.new',{'capabilities':{}})
  context=(await b.call('browsingContext.create',{'type':'tab'}))['context']
  await b.call('browsingContext.navigate',dict(context=context,url='http://127.0.0.1:5177',wait='complete'))
  for _ in range(60):
   if await b.evaluate(context,"Boolean(document.querySelector('input[type=file]'))"):break
   await asyncio.sleep(.1)
  await b.evaluate(context,"""(()=>{window.batchTrace=[];window.socketCount=0;window.lastJob=null;window.activeJobId=null;window.previousJobId=null;window.playbackProbe={pauses:0,seeks:[]};const proto=HTMLMediaElement.prototype;const pause=proto.pause;proto.pause=function(...args){if(this===document.querySelector('video'))window.playbackProbe.pauses++;return pause.apply(this,args)};const clock=Object.getOwnPropertyDescriptor(proto,'currentTime');Object.defineProperty(proto,'currentTime',{...clock,set(value){if(this===document.querySelector('video'))window.playbackProbe.seeks.push(value);return clock.set.call(this,value);}});const original=window.fetch;window.fetch=async(...args)=>{const response=await original(...args);const url=String(args[0]);if(url.includes('/api/analyze'))response.clone().json().then(data=>{const method=String(args[1]?.method || 'GET').toUpperCase();if(method==='POST' && url.includes('/api/analyze?'))window.activeJobId=data.id;window.batchTrace.push({id:data.id,method,state:data.state,progress:data.progress,ready:data.ready_through,t:document.querySelector('video')?.currentTime});if(data.id===window.activeJobId && method!=='DELETE')window.lastJob=data;}).catch(()=>{});return response;};const WS=window.WebSocket;window.WebSocket=class extends WS {constructor(...args){super(...args);window.socketCount++;}};return true})()""")
  url='http://127.0.0.1:8767/test-video'
  expr="""(async()=>{const blob=await (await fetch(URL)).blob();const f=new File([blob],NAME,{type:'video/webm'});const dt=new DataTransfer();dt.items.add(f);const input=document.querySelector('input[type=file]');input.files=dt.files;input.dispatchEvent(new Event('change',{bubbles:true}));return blob.size;})()""".replace('URL',json.dumps(url)).replace('NAME',json.dumps(video.name))
  text_size=await b.evaluate(context,expr);print('Selected bytes',text_size,flush=True)
  await asyncio.sleep(.5)
  await b.evaluate(context,"document.querySelector('video').play().then(()=>true)")
  start=time.monotonic();shots=set();last_progress=-1;ended_at=None;replaced=False
  while time.monotonic()-start<480:
   state=json.loads(await b.evaluate(context,"JSON.stringify({state:window.lastJob?.state,progress:window.lastJob?.progress,t:document.querySelector('video')?.currentTime,ended:document.querySelector('video')?.ended,chip:document.querySelector('.processing-chip')?.textContent})"))
   if state.get('ended') and ended_at is None:ended_at={'elapsed_seconds':time.monotonic()-start,'analysis_progress':state.get('progress'),'analysis_state':state.get('state')}
   progress=state.get('progress') or 0
   if args.replace_video and not replaced and state.get('state')=='processing' and progress>=args.replace_at_progress:
    await b.evaluate(context,'window.previousJobId=window.activeJobId;true')
    replacement_expr=expr.replace(json.dumps(url),json.dumps('http://127.0.0.1:8767/test-replacement')).replace(json.dumps(video.name),json.dumps(replacement.name))
    await b.evaluate(context,replacement_expr);await asyncio.sleep(.35)
    await b.evaluate(context,"window.playbackProbe={pauses:0,seeks:[]};document.querySelector('video').play().then(()=>true)")
    replaced=True;ended_at=None;print('Replaced the active file',flush=True)
   if int(progress/10)>last_progress:
    print(state,flush=True);last_progress=int(progress/10)
   marks=[]
   if state.get('state')=='processing' and progress>=10:marks.append('progress')
   for moment in (6,9,14):
    if state.get('t',0)>=moment:marks.append(str(moment))
   for mark in marks:
    if mark in shots:continue
    shot=await b.call('browsingContext.captureScreenshot',dict(context=context));(OUT/f'{label}_{mark}.png').write_bytes(base64.b64decode(shot['data']));shots.add(mark)
   if state.get('state')=='failed':raise RuntimeError(await b.evaluate(context,'window.lastJob.error'))
   if state.get('state')=='completed' and state.get('ended'):break
   await asyncio.sleep(.4)
  if args.replace_video:
   await b.evaluate(context,"(async()=>{const response=await fetch('http://127.0.0.1:8767/api/analyze/'+window.previousJobId+'?since=999999999&events_since=999999999');window.previousJob=await response.json();return window.previousJob.state})()")
  result=json.loads(await b.evaluate(context,"JSON.stringify({previousJobState:window.previousJob?.state,playback:window.playbackProbe,trace:window.batchTrace,sockets:window.socketCount,state:window.lastJob?.state,progress:window.lastJob?.progress,annotations:window.lastJob?.result?.annotations,summary:window.lastJob?.result?.summary,events:window.lastJob?.result?.events,ended:document.querySelector('video')?.ended,time:document.querySelector('video')?.currentTime,chip:document.querySelector('.processing-chip')?.textContent,errors:[...document.querySelectorAll('.error-banner')].map(x=>x.textContent)})"))
  result['first_ended']=ended_at
  if args.replace_video and result.get('previousJobState')!='cancelled':raise AssertionError('The replaced video was not cancelled')
  if result['playback']['pauses'] or result['playback']['seeks']:raise AssertionError('Analysis changed video playback: '+str(result['playback']))
  (OUT/f'{label}_batch.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
  print(json.dumps({k:v for k,v in result.items() if k not in ('trace','annotations','events')},ensure_ascii=False),flush=True)
 finally:await ws.close()
try:asyncio.run(run())
finally:
 for p in reversed(processes):
  p.terminate()
  try:p.wait(timeout=4)
  except subprocess.TimeoutExpired:p.kill();p.wait(timeout=3)
 for log in logs:log.close()
