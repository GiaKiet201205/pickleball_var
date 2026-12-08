function before(items,t) {
  let lo=0,hi=items.length;
  while(lo<hi){const mid=(lo+hi)>>1;if(items[mid].t<=t)lo=mid+1;else hi=mid;}
  return lo-1;
}

export function courtAt(items,t,fps) {
  if(!items?.length)return null;
  const i=before(items,t),a=items[i],b=items[i+1];
  if(!a?.lines || !a.corners)return null;
  if(Math.abs(t-a.t)<1e-5)return a;
  if(!b?.lines || !b.corners || a.scene!==b.scene || a.view!==b.view ||
     b.frame-a.frame>Math.max(1,Math.round(.5*fps)) || b.t<=a.t)return null;
  const xs=a.corners.map(p=>p[0]),ys=a.corners.map(p=>p[1]);
  const extent=Math.hypot(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys));
  if(a.corners.some((p,j)=>Math.hypot(p[0]-b.corners[j][0],p[1]-b.corners[j][1])>Math.max(3,.015*extent)))return null;
  const alpha=(t-a.t)/(b.t-a.t);
  return {...a,coverage:a.coverage==="partial" || b.coverage==="partial"?"partial":"full",
    lines:a.lines.map((line,j)=>line.map((p,k)=>p.map((v,l)=>v+alpha*(b.lines[j][k][l]-v))))};
}
export function ballAt(items,t,fps){
  if(!items?.length)return null;
  const i=before(items,t);
  const p=[items[i],items[i+1]].filter(Boolean).sort((a,b)=>Math.abs(a.t-t)-Math.abs(b.t-t))[0];
  return p && Math.abs(p.t-t)<=.55/fps?p:null;
}
export function contactAt(items,t,fps){
  if(!items?.length)return null;
  const i=before(items,t);
  const p=[items[i],items[i+1]].filter(Boolean).sort((a,b)=>Math.abs(a.t-t)-Math.abs(b.t-t))[0];
  // A short time window; no long-lived marker that can cross an edit.
  return p && Math.abs(p.t-t)<=Math.max(.045,.55/fps)?p:null;
}
