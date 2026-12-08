import test from "node:test";
import assert from "node:assert/strict";
import {courtAt,ballAt,contactAt} from "./bounceOverlay.mjs";
const a={t:0,frame:0,scene:1,view:"perspective",coverage:"full",corners:[[0,0],[100,0],[100,100],[0,100]],lines:[[[0,0],[100,0]]]};
const b={...a,t:.5,frame:15,corners:a.corners.map(([x,y])=>[x+1,y]),lines:[[[1,0],[101,0]]]};
test("stable court interpolates, failed or changed snapshots do not",()=>{
 assert.equal(courtAt([a,b],.25,30).lines[0][0][0],.5);
 assert.equal(courtAt([a,{...b,lines:null}],.25,30),null);
 assert.equal(courtAt([a,{...b,scene:2}],.25,30),null);
 assert.equal(courtAt([a],.25,30),null);
});
test("ball uses actual nearby observation, not a long hold",()=>{
 assert.equal(ballAt([{t:1,x:12}],1.01,30).x,12);
 assert.equal(ballAt([{t:1,x:12}],1.1,30),null);
});
test("impact marker only near event",()=>{
 assert.equal(contactAt([{t:1}],1.02,30).t,1);
 assert.equal(contactAt([{t:1}],1.2,30),null);
});
