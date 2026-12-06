import test from 'node:test';
import assert from 'node:assert/strict';
import {analysisClientId,nextAnalysisSequence} from './analysisSession.mjs';

test('a tab retains its owner across selections and request ordering increases',()=>{
 const values=new Map();globalThis.sessionStorage={getItem:k=>values.get(k),setItem:(k,v)=>values.set(k,v)};
 assert.equal(analysisClientId(),analysisClientId());
 const first=nextAnalysisSequence(),second=nextAnalysisSequence();assert.ok(second>first);
 delete globalThis.sessionStorage;
});

test('backend compatibility is checked before uploading to an obsolete queue',async()=>{
 const original=globalThis.fetch;const calls=[];
 globalThis.fetch=async(url,options)=>{calls.push({url,options});return {ok:true,json:async()=>({status:'ok'})};};
 try {
  const {startAnalysis}=await import('./api.js');
  await assert.rejects(startAnalysis(new Blob(['video']),'top','doubles'),/Backend đang chạy bản cũ/);
  assert.equal(calls.length,1);assert.ok(calls[0].url.endsWith('/api/health'));
 } finally {globalThis.fetch=original;}
});

test('uploads carry their tab and sequence and cancellation reaches the server',async()=>{
 const original=globalThis.fetch;const calls=[];
 globalThis.fetch=async(url,options)=>{calls.push({url,options});return {ok:true,json:async()=>url.endsWith('/api/health')?{status:'ok',analysis_queue_protocol:1}:{id:'test',state:'queued'}};};
 try {
  const {startAnalysis,cancelAnalysis}=await import('./api.js');
  await startAnalysis(new Blob(['video']),'side','doubles',undefined,'queue-test-client',2);
  assert.ok(calls[1].url.includes('client_id=queue-test-client'));assert.ok(calls[1].url.includes('client_sequence=2'));
  await cancelAnalysis('test');assert.equal(calls[2].options.method,'DELETE');assert.equal(calls[2].options.keepalive,true);
 } finally {globalThis.fetch=original;}
});
