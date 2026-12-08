import {useEffect, useRef, useState} from "react";
import {API_BASE} from "./api.js";
import {courtAt, ballAt, contactAt} from "./bounceOverlay.mjs";

async function read(response) {
  const data=await response.json().catch(()=>({}));
  if(!response.ok) throw new Error(data.detail || "Không kết nối được backend.");
  return data;
}

function discard(id) {
  return fetch(API_BASE+"/api/video-bounce/"+id,{method:"DELETE",keepalive:true});
}

function VideoOverlay({source,result,videoRef}) {
  const canvasRef=useRef(null);
  useEffect(()=>{
    const video=videoRef.current, canvas=canvasRef.current;
    if(!video || !canvas)return;
    let handle=null, stopped=false;
    const draw=(time)=>{
      const bounds=canvas.getBoundingClientRect(), dpr=window.devicePixelRatio || 1;
      const w=Math.round(bounds.width*dpr),h=Math.round(bounds.height*dpr);
      if(canvas.width!==w)canvas.width=w;
      if(canvas.height!==h)canvas.height=h;
      const ctx=canvas.getContext("2d");
      ctx.clearRect(0,0,w,h);
      if(!result || !video.videoWidth || !video.videoHeight)return;
      const fit=Math.min(w/video.videoWidth,h/video.videoHeight);
      const left=(w-video.videoWidth*fit)/2,top=(h-video.videoHeight*fit)/2;
      const xy=p=>[left+p[0]*fit,top+p[1]*fit];
      const g=courtAt(result.court,time,result.fps);
      ctx.save();
      ctx.beginPath();ctx.rect(left,top,video.videoWidth*fit,video.videoHeight*fit);ctx.clip();
      ctx.strokeStyle="#ffd84b";ctx.lineWidth=2*dpr;
      if(g) for(const [a,b] of g.lines){
        ctx.beginPath();ctx.moveTo(...xy(a));ctx.lineTo(...xy(b));ctx.stroke();
      }
      const ball=ballAt(result.ball,time,result.fps);
      if(ball){
        ctx.beginPath();ctx.arc(...xy([ball.x,ball.y]),Math.max(4*dpr,(ball.radius_px || 3)*fit),0,Math.PI*2);
        ctx.strokeStyle="#40eaa2";ctx.lineWidth=2*dpr;ctx.stroke();
      }
      const contact=contactAt(result.contacts,time,result.fps);
      if(contact){
        const [x,y]=xy(contact.contact_px || contact.ball_center_px);
        ctx.strokeStyle="#ff5a60";ctx.lineWidth=2*dpr;
        ctx.beginPath();ctx.arc(x,y,9*dpr,0,Math.PI*2);ctx.moveTo(x-12*dpr,y);ctx.lineTo(x+12*dpr,y);
        ctx.moveTo(x,y-12*dpr);ctx.lineTo(x,y+12*dpr);ctx.stroke();
        ctx.font="bold "+12*dpr+"px system-ui";ctx.fillStyle="#ff5a60";
        ctx.fillText(contact.contact_px?"ĐIỂM NẢY ƯỚC LƯỢNG":"NGHI VA CHẠM (TÂM BÓNG)",Math.max(left,x-60*dpr),Math.max(top+18*dpr,y-15*dpr));
      }
      ctx.font="bold "+12*dpr+"px system-ui";ctx.fillStyle=g?"#ffd84b":"#fff";
      ctx.fillText(g?(g.coverage==="partial"?"SÂN MỘT PHẦN":"SÂN ƯỚC LƯỢNG"):"CHƯA NHẬN DIỆN SÂN",left+10*dpr,top+22*dpr);
      ctx.restore();
    };
    const refresh=()=>draw(video.currentTime);
    const tick=(_,meta)=>{
      if(stopped)return;
      draw(meta?.mediaTime ?? video.currentTime);
      handle=video.requestVideoFrameCallback(tick);
    };
    if(video.requestVideoFrameCallback)handle=video.requestVideoFrameCallback(tick);
    for(const event of ["loadedmetadata","seeked","timeupdate","pause"])video.addEventListener(event,refresh);
    const observer=new ResizeObserver(refresh);observer.observe(canvas);
    refresh();
    return ()=>{
      stopped=true;observer.disconnect();
      if(handle!==null)video.cancelVideoFrameCallback?.(handle);
      for(const event of ["loadedmetadata","seeked","timeupdate","pause"])video.removeEventListener(event,refresh);
    };
  },[source,result,videoRef]);
  return <div className="video-frame">
    <video ref={videoRef} src={source} controls playsInline preload="metadata"/>
    <canvas className="video-overlay" ref={canvasRef}/>
  </div>;
}

export default function VideoBounceApp(){
  const [file,setFile]=useState(null),[source,setSource]=useState("");
  const [job,setJob]=useState(null),[error,setError]=useState("");
  const [online,setOnline]=useState(null),[courtOnly,setCourtOnly]=useState(false);
  const videoRef=useRef(null),session=useRef(null);
  const busy=!!session.current && ["uploading","queued","processing","cancelling"].includes(job?.state);
  const result=job?.state==="completed"?job.result:null;

  useEffect(()=>{
    if(!file){setSource("");return;}
    const url=URL.createObjectURL(file);setSource(url);
    return ()=>URL.revokeObjectURL(url);
  },[file]);
  useEffect(()=>{
    let alive=true;
    const ping=()=>fetch(API_BASE+"/api/health").then(read).then(x=>{if(alive)setOnline(x.video_bounce_protocol===1);}).catch(()=>{if(alive)setOnline(false);});
    ping();const timer=setInterval(ping,3000);
    return ()=>{alive=false;clearInterval(timer);};
  },[]);
  useEffect(()=>()=>{
    const s=session.current;
    if(s){s.closed=true;clearTimeout(s.timer);if(s.id)discard(s.id).catch(()=>{});}
  },[]);
  function clear(){
    const s=session.current;
    if(s){s.closed=true;clearTimeout(s.timer);if(s.id)discard(s.id).catch(()=>{});}
    session.current=null;setJob(null);setError("");
  }
  function choose(next){
    if(!next || busy)return;
    clear();setFile(next);
  }
  async function start(){
    if(!file || busy)return;
    clear();
    const s={closed:false,id:null,timer:null};session.current=s;
    setJob({state:"uploading",progress:0,stage:"Đang chuyển video vào file tạm"});
    async function poll(){
      if(s.closed)return;
      try{
        const next=await read(await fetch(API_BASE+"/api/analyze/"+s.id));
        if(s.closed)return;
        setJob(next);
        if(["queued","processing","cancelling"].includes(next.state))s.timer=setTimeout(poll,450);
        else if(next.state==="failed")setError(next.error || "Phân tích thất bại.");
      }catch(e){if(!s.closed){setError(e.message);setJob({state:"failed"});if(s.id)discard(s.id).catch(()=>{});}}
    }
    try{
      const query=new URLSearchParams({filename:file.name,court_only:String(courtOnly)});
      // Raw File body: no FormData, no second multipart spool file.
      const created=await read(await fetch(API_BASE+"/api/video-bounce?"+query,{
        method:"POST",headers:{"Content-Type":"application/octet-stream"},body:file
      }));
      s.id=created.id;
      if(s.closed){await discard(s.id);return;}
      setJob({state:"queued",progress:0,stage:"Đang chờ xử lý"});
      poll();
    }catch(e){if(!s.closed){setError(e.message);setJob({state:"failed"});}}
  }
  async function cancel(){
    const s=session.current;
    if(!s?.id || !busy)return;
    setJob(x=>({...x,state:"cancelling",stage:"Đang dừng xử lý"}));
    try{await read(await fetch(API_BASE+"/api/analyze/"+s.id,{method:"DELETE"}));}
    catch(e){setError(e.message);}
  }
  function seek(t){
    const video=videoRef.current;
    if(video && Number.isFinite(t)){video.pause();video.currentTime=t;}
  }
  return <main className="page-shell">
    <header className="topbar">
      <a className="brand" href="/"><span className="brand-mark">P</span><span>pickleball<span className="brand-muted">.lab</span></span></a>
      <span className={"service-state "+(online?"online":online===false?"offline":"")}><i/>{online?"Backend sẵn sàng":online===false?"Backend chưa sẵn sàng":"Đang kết nối"}</span>
    </header>
    <section className="intro"><div><div className="eyebrow">VIDEO BOUNCE</div><h1>Nhận diện sân và điểm bóng nảy</h1><p>Video gốc + lớp phủ AI · Không xuất video mới.</p></div></section>
    {error && <div className="error-banner" role="alert">{error}</div>}
    {online===false && <div className="warning-banner">Khởi động lại backend tại cổng 8000 bằng phiên bản mới.</div>}
    <section className="upload-toolbar" style={{flexWrap:"wrap"}}>
      <label className="text-button file-replace">Chọn video<input type="file" accept="video/*,.mkv,.mts" disabled={busy} onChange={e=>{choose(e.target.files?.[0]);e.target.value="";}}/></label>
      <label style={{fontSize:12}}><input type="checkbox" checked={courtOnly} disabled={busy} onChange={e=>{setCourtOnly(e.target.checked);clear();}}/> Chỉ nhận diện sân</label>
      {file && <span style={{fontSize:12}}>{file.name} · {(file.size/1048576).toFixed(1)} MB</span>}
      <button type="button" className="analyze-button" disabled={!file || busy || !online} onClick={start}>Phân tích video</button>
      {busy && job?.state!=="uploading" && <button type="button" className="text-button" disabled={job?.state==="cancelling"} onClick={cancel}>Dừng</button>}
      {file && <button type="button" className="text-button" disabled={busy} onClick={()=>{clear();setFile(null);}}>Đóng video</button>}
    </section>
    <section className="analysis-grid">
      <article className="panel video-panel">
        <div className="panel-heading"><div><h2>Video gốc</h2><p>{file?.name || "Chọn một video pickleball"}</p></div></div>
        {file && source ? <VideoOverlay source={source} result={result} videoRef={videoRef}/> :
          <label className="dropzone" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();choose(e.dataTransfer.files?.[0]);}}>
            <input type="file" accept="video/*,.mkv,.mts" onChange={e=>choose(e.target.files?.[0])}/><span className="upload-icon">↑</span><strong>Chọn hoặc kéo thả video</strong>
          </label>}
        {job && <div className="progress-area"><div className="progress-label"><span>{job.stage || job.state}</span><b>{job.progress || 0}%</b></div>
          <div className="progress-track" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={job.progress || 0}><span style={{width:(job.progress || 0)+"%"}}/></div></div>}
        <div style={{padding:"0 16px 16px",fontSize:12,lineHeight:1.8,color:"#718278"}}>Vàng: vạch sân · Xanh: bóng quan sát được · Đỏ: điểm nảy ứng viên. Lớp phủ xuất hiện sau khi phân tích xong. Không phán IN/OUT.</div>
      </article>
      <article className="panel" style={{paddingBottom:14}}>
        <div className="panel-heading"><div><h2>Kết quả nhận diện</h2><p>{result?result.contacts.length+" điểm nghi bóng nảy":"Chưa có kết quả"}</p></div></div>
        <div style={{padding:"0 16px",fontSize:13,lineHeight:1.7}}>
          <p>Sân: <b>{result?(result.court_status==="detected"?"Đã tìm thấy vạch ở một số khung hình":"Chưa nhận diện được"):"—"}</b></p>
          <p>Điểm bóng đo được: <b>{result?.ball.length ?? "—"}</b></p>
          {result && <p>Model: {result.model}</p>}
          {result?.contacts.length===0 && <p>Không tìm được ứng viên đủ bằng chứng.</p>}
          {result?.contacts.map((e,i)=><button type="button" key={i} onClick={()=>seek(e.t)} style={{display:"block",width:"100%",marginTop:8,padding:10,textAlign:"left",border:"1px solid #dfe8e1",borderRadius:8,background:"#fafcfb"}}>
            <b>#{i+1} · {e.t.toFixed(3)} s</b><br/>{e.ground_contact==="shadow_supported"?"Có bằng chứng bóng đổ":"Ứng viên từ quỹ đạo"} · Cần xem lại<br/>
            {e.contact_px?"Điểm tiếp xúc ước lượng":"Chưa xác định điểm tiếp xúc"}
          </button>)}
        </div>
      </article>
    </section>
    <p style={{fontSize:12,margin:"18px 0",color:"#718278"}}>Không ghi video kết quả hoặc JSON xuống ổ đĩa. Backend cần một bản video tạm trong lúc phân tích và tự xóa khi kết thúc; kết quả chỉ nằm trong RAM của phiên.</p>
  </main>;
}
