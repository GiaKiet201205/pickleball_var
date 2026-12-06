"""Manual regression: play a real video at 1x in isolated headless Firefox.

No training. Requires Firefox, the project venv and installed frontend packages.
Example: .venv/bin/python scripts/22_check_playback.py --video path/to/video.webm --label top
"""
import asyncio,base64,json,os,subprocess,sys,time,uuid
from pathlib import Path
import websockets
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--video',type=Path,required=True)
parser.add_argument('--label',default='playback')
parser.add_argument('--capture-at',type=float,default=8.,help='Source time for the unpaused playback screenshot')
args=parser.parse_args()
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'/'realtime_debug';OUT.mkdir(parents=True,exist_ok=True)
label=''.join(c for c in args.label if c.isalnum() or c in '_-') or 'playback'
video=args.video.resolve()
if not video.is_file():parser.error('Video does not exist')
Path('/tmp/pickvar_test_server.py').write_text("from backend.app.main import app\nfrom fastapi.middleware.cors import CORSMiddleware\nfrom fastapi.responses import FileResponse\napp.add_middleware(CORSMiddleware,allow_origins=['http://127.0.0.1:5177'],allow_methods=['*'],allow_headers=['*'])\n@app.get('/test-video')\ndef test_video():return FileResponse("+repr(str(video))+",media_type='video/webm')\n")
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
  await b.evaluate(context,"""(()=>{window.frameTrace=[];window.frameSent={};const Base=window.WebSocket;window.WebSocket=class extends Base {constructor(...args){super(...args);this.addEventListener('message',e=>{try{const x=JSON.parse(e.data);if(x.type==='frame_result')window.frameTrace.push({at:performance.now(),mediaTime:document.querySelector('video')?.currentTime,rtt:performance.now()-(window.frameSent[x.sequence]||performance.now()),players:x.annotation?.players,ball:x.annotation?.ball,ballState:x.annotation?.ball_state,ballSegment:x.annotation?.ball_seg,primary:x.annotation?.primary_view,source:x.source_time,people:x.annotation?.players?.length||0,camera:x.effective_camera,ms:x.frame_processing_ms,received:x.received_fps,events:(x.events_delta||[]).concat(x.provisional_events||[]),limited:x.coverage_limited,error:x.message});if(x.type==='error')window.frameTrace.push({error:x.message});}catch{}});}send(x){if(x instanceof ArrayBuffer){const n=new DataView(x).getUint32(0,true);const h=JSON.parse(new TextDecoder().decode(new Uint8Array(x,4,n)));window.frameSent[h.sequence]=performance.now();}return super.send(x);}};return true;})()""")
  await b.evaluate(context,"""(()=>{window.overlayTrace={trail:0,paddle:0,calls:[],strokeFaults:0};const proto=CanvasRenderingContext2D.prototype;const stroke=proto.stroke,fill=proto.fillText;proto.stroke=function(...args){if(String(this.strokeStyle).includes('66, 227, 194'))window.overlayTrace.trail++;if(['#ffc84d','#62a7ff'].includes(this.strokeStyle))window.overlayTrace.paddle++;return stroke.apply(this,args)};proto.fillText=function(text,...args){if(String(text).startsWith('LỖI'))window.overlayTrace.strokeFaults++;if(/^(IN|OUT|XEM LẠI)/.test(text))window.overlayTrace.calls.push({text,t:document.querySelector('video')?.currentTime});return fill.call(this,text,...args)};return true})()""")
  url='http://127.0.0.1:8767/test-video'
  expr="""(async()=>{const blob=await (await fetch(URL)).blob();const f=new File([blob],NAME,{type:'video/webm'});const dt=new DataTransfer();dt.items.add(f);const input=document.querySelector('input[type=file]');input.files=dt.files;input.dispatchEvent(new Event('change',{bubbles:true}));return blob.size;})()""".replace('URL',json.dumps(url)).replace('NAME',json.dumps(video.name))
  size=await b.evaluate(context,expr);print('Selected bytes',size,flush=True)
  await asyncio.sleep(.3);await b.evaluate(context,"document.querySelector('video').play().then(()=>true)");await b.evaluate(context,"document.querySelector('video').scrollIntoView({block:'center'});true")
  start=time.monotonic();screenshot=False;callshot=False;trailSamples=[]
  while time.monotonic()-start<max(30,await b.evaluate(context,"document.querySelector('video').duration")+10):
   state=json.loads(await b.evaluate(context,"JSON.stringify({t:document.querySelector('video')?.currentTime,ended:document.querySelector('video')?.ended,n:window.frameTrace.length,trailTime:document.querySelector('.video-overlay')?.dataset.trailTime,trailSource:document.querySelector('.video-overlay')?.dataset.trailSource,callTime:document.querySelector('.video-overlay')?.dataset.callTime})"))
   trailSamples.append(state)
   if not screenshot and state.get('t',0)>=args.capture_at:
    shot=await b.call('browsingContext.captureScreenshot',dict(context=context));(OUT/f'{label}_mid.png').write_bytes(base64.b64decode(shot['data']));screenshot=True
    print('Mid-video',state,flush=True)
   if not callshot and await b.evaluate(context,"window.overlayTrace.calls.length>5 && document.querySelector('video').currentTime-window.overlayTrace.calls.at(-1).t<.15"):
    shot=await b.call('browsingContext.captureScreenshot',dict(context=context));(OUT/f'{label}_call.png').write_bytes(base64.b64decode(shot['data']));callshot=True
   if state.get('ended'):break
   await asyncio.sleep(.4)
  await asyncio.sleep(2)
  result=json.loads(await b.evaluate(context,"JSON.stringify({overlay:window.overlayTrace,trace:window.frameTrace,time:document.querySelector('video').currentTime,ended:document.querySelector('video').ended,stats:[...document.querySelectorAll('.player-touch-card')].map(x=>x.innerText),errors:[...document.querySelectorAll('.error-banner')].map(x=>x.innerText),text:document.body.innerText})"))
  result['trailSamples']=trailSamples
  (OUT/f'{label}_browser.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
  print(json.dumps({k:v for k,v in result.items() if k not in ('trace','text','overlay','trailSamples')},ensure_ascii=False),flush=True)
  print('Canvas',dict(trail=result['overlay']['trail'],paddle=result['overlay']['paddle'],calls=len(result['overlay']['calls'])),flush=True)
  print('Responses',len(result['trace']),'people counts',[x.get('people') for x in result['trace']],'events',sum(len(x.get('events',[])) for x in result['trace']),flush=True)
 finally:await ws.close()
try:asyncio.run(run())
finally:
 for p in reversed(processes):
  p.terminate()
  try:p.wait(timeout=4)
  except subprocess.TimeoutExpired:p.kill();p.wait(timeout=3)
 for log in logs:log.close()
