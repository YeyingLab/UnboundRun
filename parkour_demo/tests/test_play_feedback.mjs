import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {webcrypto} from 'node:crypto';
if(!globalThis.crypto)Object.defineProperty(globalThis,"crypto",{value:webcrypto});
const source=readFileSync(new URL('../frontend/play_feedback.js',import.meta.url),'utf8');
const {PlayFeedback}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
const course=index=>({index,data:{run_seed:42,style:'mediterranean',plan_id:'a'.repeat(24),info:{skills:[
 {id:'skill_1',action:'gap_jump',segment_index:2,ordinal:1,action_ordinal:1,t0:2,duration_s:1},
 {id:'skill_2',action:'slide',segment_index:5,ordinal:2,action_ordinal:1,t0:4,duration_s:1}]}}});
test('records a manual completion once with its actual input',()=>{
 const f=new PlayFeedback(),c=course(0);f.observe(c,0,false);f.input('KeyW',1.8,c);f.observe(c,3.01,true);f.observe(c,3.1,true);
 assert.equal(f.pending.length,1);assert.equal(f.pending[0].outcome,'success');assert.equal(f.pending[0].inputs[0].t,1.8);
});
test('automatic play never creates ability evidence',()=>{
 const f=new PlayFeedback();f.observe(course(0),6,false);assert.equal(f.pending.length,0);
});
test('failure survives retry and reports do not duplicate',()=>{
 const f=new PlayFeedback(),c=course(0);f.observe(c,2.2,true,true,'timing');f.observe(c,2.2,true,true,'timing');
 assert.equal(f.pending.length,1);const previous=f.lastFailure;f.newAttempt();assert.equal(f.lastFailure.event_id,previous.event_id);
 f.input('KeyW',1.8,c);f.observe(c,3.1,true);assert.equal(f.pending.length,2);assert.notEqual(f.pending[0].attempt_id,f.pending[1].attempt_id);
 f.acknowledge([f.pending[0].event_id]);assert.equal(f.pending.length,1);
});
test('inputs from a previous chunk cannot satisfy another chunk',()=>{
 const f=new PlayFeedback();f.input('KeyW',1.8,course(0));f.observe(course(0),3.1,true);f.observe(course(1),2.2,true,true,'timing');
 assert.equal(f.pending[1].inputs.length,0);assert.equal(f.pending[1].index,1);
});
test('a landing collision belongs to the preceding jump',()=>{
 const f=new PlayFeedback(),c=course(0);f.input('KeyW',1.8,c);f.observe(c,3.01,true);
 f.observe(c,3.1,true,true,'collision');f.observe(c,3.1,true,true,'collision');
 assert.equal(f.lastFailure.skill_id,'skill_1');assert.equal(f.lastFailure.failure,'collision');
 assert.equal(f.pending.length,2);assert.equal(f.recent.length,1);
});
test('identifiers also work when randomUUID is unavailable',()=>{
 const original=globalThis.crypto;
 Object.defineProperty(globalThis,'crypto',{value:{getRandomValues:array=>original.getRandomValues(array)},configurable:true});
 try{assert.match(new PlayFeedback().sessionId,/^[0-9a-f]{32}$/);}finally{Object.defineProperty(globalThis,'crypto',{value:original,configurable:true});}
});
