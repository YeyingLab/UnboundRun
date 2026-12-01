// The dataset generator supplies fresh geometry and its native 48 Hz first-person rig.
// Rendering interpolates that rig at the video model's 40 Hz sampling rate.
import {createTrainingRenderer,rotMatrix} from './training_renderer.js';
import {createPoseView} from './pose_world.js';
import {PlayFeedback,inputWindow} from './play_feedback.js';
const DEG=Math.PI/180,LANE_CM=150;
const names={stand:'准备',run:'奔跑',turn:'转弯',gap_jump:'跨楼跳跃',long_jump:'远跳',drop:'下落',land:'落地',safety_roll:'安全翻滚',vault:'翻越',slide:'下滑',climb:'攀爬',wall_run:'墙跑',balance:'平衡',look_around:'环顾',lane_left:'向左换道',lane_right:'向右换道',bridge:'过桥'};
const jumpMoves=new Set(['gap_jump','long_jump','vault','climb','wall_run']);
const lowMoves=new Set(['slide','safety_roll']);
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const angle=(a,b,u)=>a+((b-a+540)%360-180)*u;
export function unpackCourse(data){
 for(const [key,value]of Object.entries(data.packed)){let bytes;if(Uint8Array.fromBase64)bytes=Uint8Array.fromBase64(value);else{const raw=atob(value);bytes=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);}data[key]=key==='move'?bytes:new Float32Array(bytes.buffer);}
 if(data.dynamic_prims){data.prims=new Float32Array(data.primitive_count*12);for(const [i,p]of data.dynamic_prims)data.prims.set(p,i*12);delete data.dynamic_prims;}
 delete data.packed;return data;
}
function sample(array,stride,step,out,angles=[]){const a=Math.floor(step),b=Math.min(a+1,array.length/stride-1),u=step-a;for(let i=0;i<stride;i++)out[i]=angles.includes(i)?angle(array[a*stride+i],array[b*stride+i],u):array[a*stride+i]*(1-u)+array[b*stride+i]*u;return out;}
export function dynamicPose(data,entry,step){
 const [v0,v1]=entry.v;if(step<v0||(v1>=0&&step>=v1))return null;
 const keys=entry.k;let low=0,high=keys.length-1;while(low+1<high){const mid=(low+high)>>1;if(keys[mid][0]<step)low=mid;else high=mid;}
 let a=keys[low],b=keys[high];if(step<=keys[0][0])a=b=keys[0];if(step>=keys.at(-1)[0])a=b=keys.at(-1);
 const u=a===b?0:(step-a[0])/Math.max(1,b[0]-a[0]),v=Array.from({length:9},(_,i)=>a[i+1]+(b[i+1]-a[i+1])*u),p=Array.from(data.prims.subarray(entry.i*12,entry.i*12+12));
 p.splice(1,9,v[0],v[1],v[2],v[6],v[7],v[8],v[3],v[4]+(entry.spin||0)*step,v[5]);return p;
}
export async function createWorld(canvas,width=832,height=480,seed=339040960,options={}){
 const view=options.remote?createPoseView(canvas,width,height):await createTrainingRenderer(canvas,width,height);
 const drawBody=view.body;view.body=(course,body)=>{course.renderBody=Array.from(body);drawBody(course,body);};
 const state={distance:0,x:0,lane:0,y:0,vy:0,speed:0,coins:0,score:0,coinGoal:0,won:false,action:'准备',dead:false,seed,generated:0,removed:0,elapsed:0,failures:0,loading:false,error:null,courseIndex:0};
 let chunks=[],current=null,next=null,prefetchPromise=null,ready=Promise.resolve(),generation=0,time=0,manualLane=0,lane=0,autoMode=true,lastFeet=null,coinsBase=0;
 let jumpAt=-100,slideAt=-100,freeJump=-100,freeSlide=-100,lookYaw=0,lookPitch=0,lookTarget=[0,0],lastCam=null,lastJoints=null,blend=null;
 const feedback=new PlayFeedback();let failureKind='other';
 const cam=new Float32Array(7),feet=new Float32Array(3),rot=new Float32Array(3),joints=new Float32Array(66);
 const world={...view,state,feedback,get segments(){return chunks;},get ready(){return ready;},get current(){return current;},get planId(){return options.planId||'';},setPlan(planId,style){options.planId=planId||'';if(style)options.style=style;},get time(){return time;},get cameraPose(){return Array.from(cam);},reset,startChallenge,resize:view.resize,update,action,minimap,seek,snapshot,look(dx,dy){lookTarget[0]=clamp(lookTarget[0]+dx*.12,-65,65);lookTarget[1]=clamp(lookTarget[1]+dy*.1,-30,35);}};
 function snapshot(){return {cam:Array.from(cam),chunks:chunks.filter(c=>c.root.visible).map(c=>({seed:c.data.run_seed,index:c.index,style:c.data.style,plan_id:c.data.plan_id||'',yaw:c.yaw,offset:c.offset.slice(),step:c.renderStep,manual:c.manual,collected:c.manual?Array.from(c.collected):[],clip:c.material.uniforms.u_clip.value.toArray(),clip2:c.material.uniforms.u_clip2.value.toArray(),...(c.bodyCylinder.visible&&c.renderBody?{body:c.renderBody.slice()}:{})}))};}
 function point(chunk,p){const c=Math.cos(chunk.yaw*DEG),s=Math.sin(chunk.yaw*DEG);return [c*p[0]-s*p[1]+chunk.offset[0],s*p[0]+c*p[1]+chunk.offset[1],p[2]+chunk.offset[2]];}
 async function load(index,token){const url=options.fixture||`/api/course?seed=${state.seed}&index=${index}&style=${options.style||'mediterranean'}${options.remote?'&controller=true':''}${options.planId?'&plan_id='+encodeURIComponent(options.planId):''}`,r=await fetch(url);if(!r.ok)throw Error('关卡生成失败，请稍后重试');const data=unpackCourse(await r.json());if(token!==generation)return null;
  const course=view.buildCourse(data);course.index=index;course.yaw=0;course.offset=[0,0,0];course.collected=new Set();course.root.visible=false;state.generated++;return course;
 }
 function place(chunk,yaw,offset){chunk.yaw=yaw;chunk.offset=offset;chunk.root.rotation.z=yaw*DEG;chunk.root.position.set(...offset);chunk.root.updateMatrixWorld(true);}
 function firstRun(chunk){return chunk.data.segments.find(s=>s.label==='run')?.t0||0;}
 function prefetch(){if(options.fixture||next||prefetchPromise||!current)return;const token=generation,index=current.index+1;
  prefetchPromise=load(index,token).then(course=>{if(!course)return;next=course;chunks.push(course);attachNext();}).catch(e=>{if(token===generation){state.error=e.message;state.action='等待关卡 · 点击重试';}}).finally(()=>{if(token===generation)prefetchPromise=null;});
 }
 function attachNext(){const d=current.data,last=d.steps-1,lastFoot=Array.from(d.feet.subarray(last*3,last*3+3)),end=point(current,lastFoot),yaw=d.rot[last*3+1]+current.yaw,ns=firstRun(next)*next.data.sim_hz,nf=sample(next.data.feet,3,ns,new Float32Array(3)),nr=sample(next.data.rot,3,ns,new Float32Array(3),[0,1,2]),delta=yaw-nr[1],c=Math.cos(delta*DEG),s=Math.sin(delta*DEG);
  place(next,delta,[end[0]-(c*nf[0]-s*nf[1]),end[1]-(s*nf[0]+c*nf[1]),end[2]-nf[2]]);
  const normal=[Math.cos(yaw*DEG),Math.sin(yaw*DEG),0],w=-(normal[0]*end[0]+normal[1]*end[1]);next.material.uniforms.u_clip.value.set(-normal[0],-normal[1],0,-w);next.seam={point:end,normal,w};
 }
 async function reset(newSeed=seed,style=options.style){feedback.newAttempt();failureKind='other';options.style=style;const token=++generation;for(const c of chunks)c.dispose();chunks=[];current=next=null;prefetchPromise=null;time=0;manualLane=lane=0;autoMode=true;coinsBase=0;lastFeet=lastCam=lastJoints=blend=null;jumpAt=slideAt=freeJump=freeSlide=-100;lookYaw=lookPitch=0;lookTarget=[0,0];Object.assign(state,{distance:0,coins:0,score:0,coinGoal:0,won:false,dead:false,seed:Number(newSeed)>>>0,generated:0,removed:0,elapsed:0,loading:true,error:null,action:'生成训练集规格关卡…',courseIndex:0});
  ready=load(0,token).then(course=>{if(!course)return;current=course;chunks.push(course);current.root.visible=true;place(course,0,[0,0,0]);state.loading=false;update(0,true);prefetch();}).catch(e=>{if(token===generation){state.loading=false;state.error=e.message;state.action=e.message;}throw e;});return ready;
 }
 function startChallenge(goal){if(!Number.isInteger(goal)||goal<1||goal>100000)throw Error('金币目标请输入 1–100000 的整数');state.coinGoal=goal;state.won=false;}
 function action(code){if(state.dead||state.won||state.loading)return;feedback.input(code,time,current);if(code==='KeyA')manualLane=clamp(Math.round(lane)-1,-1,1);if(code==='KeyD')manualLane=clamp(Math.round(lane)+1,-1,1);if(code==='KeyW'||code==='Space'){jumpAt=time;const s=current.data.segments.find(s=>time>=s.t0-inputWindow(s).early&&time<s.t0+s.dur&&jumpMoves.has(s.label));if(!s)freeJump=time;}if(code==='KeyS'){slideAt=time;const s=current.data.segments.find(s=>time>=s.t0-inputWindow(s).early&&time<s.t0+s.dur&&lowMoves.has(s.label));if(!s)freeSlide=time;}}
 function die(reason,kind='other'){if(state.dead)return;failureKind=kind;state.dead=true;state.failures++;state.action=reason+' · R 重试';}
 function dynamics(chunk,step,manual=false){chunk.renderStep=step;chunk.manual=manual;for(const group of chunk.dynamicMeshes){let count=0;for(const entry of group.entries){const base=chunk.data.prims.subarray(entry.i*12,entry.i*12+12);let p;
    if(manual&&base[10]===7){if(chunk.collected.has(entry.i))continue;p=Array.from(base);p[8]+=(entry.spin||0)*step;
      const torso=[feet[0],feet[1],feet[2]+90];if(Math.hypot(p[1]-torso[0],p[2]-torso[1],(p[3]-torso[2])*.7)<105){chunk.collected.add(entry.i);state.coins++;continue;}}
    else p=dynamicPose(chunk.data,entry,step);if(!p)continue;view.pose(group.mesh,count++,p);
   }group.mesh.count=count;view.dirty(group.mesh);}}
 function activateNext(){const previous=current,token=generation;if(!next){state.loading=true;state.action=state.error||'正在生成前方屋顶…';if(!prefetchPromise)prefetch();return false;}
  coinsBase=state.coins;current=next;next=null;current.root.visible=true;previous.bodyCylinder.visible=previous.bodySphere.visible=false;time=firstRun(current);state.courseIndex=current.index;manualLane=lane=0;jumpAt=slideAt=freeJump=freeSlide=-100;
  blend=lastCam&&{cam:lastCam.slice(),joints:lastJoints.slice(),start:time};if(blend){blend.cam[4]-=lookYaw;blend.cam[3]+=lookPitch;}lastFeet=null;state.loading=false;prefetch();return token===generation;
 }
 function seek(step,{auto=true,mode='shade'}={}){if(!current)return;time=clamp(step,0,current.data.steps-1)/current.data.sim_hz;lastFeet=null;return update(0,auto,1,true,mode);}
 function update(dt=0,automatic=autoMode,speed=1,draw=true,mode='shade'){
  if(!current||state.dead||state.won)return false;autoMode=automatic;
  const max=(current.data.steps-1)/current.data.sim_hz;
  if(time+dt*speed>=max&&!options.fixture){if(!activateNext())return false;}else time=clamp(time+dt*speed,0,max);
  state.loading=false;state.elapsed+=dt*speed;const d=current.data,step=clamp(time*d.sim_hz,0,d.steps-1),nativeLane=sample(d.lane,1,step,new Float32Array(1))[0];
  sample(d.cam,7,step,cam,[3,4,5]);sample(d.feet,3,step,feet);sample(d.rot,3,step,rot,[0,1,2]);sample(d.joints,66,step,joints);
  const bodyRot=rotMatrix(...rot);for(let j=0;j<22;j++){const x=joints[j*3],y=joints[j*3+1],z=joints[j*3+2];for(let i=0;i<3;i++)joints[j*3+i]=feet[i]+x*bodyRot[i]+y*bodyRot[3+i]+z*bodyRot[6+i];}
  const move=d.move_names[d.move[Math.floor(step)]],segment=d.segments.find(s=>time>=s.t0&&time<s.t0+s.dur)||d.segments.at(-1);state.action=names[move]||move;
  if(automatic){lane=nativeLane;manualLane=clamp(Math.round(nativeLane),-1,1);state.coins=coinsBase+Math.round(d.score[Math.floor(step)]);}
  else{
   lane+=(manualLane-lane)*Math.min(1,dt*12);const right=[-Math.sin(rot[1]*DEG),Math.cos(rot[1]*DEG)],offset=(lane-nativeLane)*LANE_CM;
   for(let i=0;i<2;i++){feet[i]+=right[i]*offset;cam[i]+=right[i]*offset;for(let j=0;j<22;j++)joints[j*3+i]+=right[i]*offset;}
   if(jumpMoves.has(move)&&time>segment.t0+inputWindow(segment).late&&jumpAt<segment.t0-inputWindow(segment).early)die(move==='climb'?'未抓住墙沿':move==='wall_run'?'错过墙跑起点':'未及时跳跃','timing');
   if(lowMoves.has(move)&&time>segment.t0+inputWindow(segment).late&&slideAt<segment.t0-inputWindow(segment).early)die('未及时下滑 / 翻滚','timing');
   const jt=time-freeJump,st=time-freeSlide;let dz=0;if(jt>=0&&jt<.72){dz=160*Math.sin(Math.PI*jt/.72);state.action='跳跃';}if(st>=0&&st<.8){dz=-90*Math.sin(Math.PI*st/.8);state.action='下滑';}cam[2]+=dz;for(let j=0;j<22;j++)joints[j*3+2]+=dz;
   // Native oriented lane barriers retain their actual centimetre dimensions.
   for(const ob of d.obstacles){if(!['lane_barrier','fallen_rock'].includes(ob.type))continue;const p=ob.center_cm,s=ob.size_cm,r=ob.yaw*DEG,dx=feet[0]-p[0],dy=feet[1]-p[1],x=dx*Math.cos(r)+dy*Math.sin(r),y=-dx*Math.sin(r)+dy*Math.cos(r);if(Math.abs(x)<s[0]/2+17&&Math.abs(y)<s[1]/2+17&&feet[2]+dz<p[2]+s[2]/2-8&&feet[2]+dz+130>p[2]-s[2]/2)die('碰到障碍物','collision');}
  }
  state.lane=lane;state.x=feet[0]/100;state.y=feet[2]/100;
  dynamics(current,step,!automatic);view.body(current,joints);current.bodyCylinder.visible=current.bodySphere.visible=true;
  const transformedCam=point(current,cam);cam.set(transformedCam,0);cam[4]+=current.yaw;
  const worldJoints=new Float32Array(66);for(let j=0;j<22;j++)worldJoints.set(point(current,joints.subarray(j*3,j*3+3)),j*3);
  if(blend){const u=clamp((time-blend.start)/.45,0,1),a=(1-u)**2;for(let i=0;i<7;i++)cam[i]=[3,4,5].includes(i)?angle(cam[i],blend.cam[i],a):cam[i]*(1-a)+blend.cam[i]*a;
   // Blend body offsets relative to moving camera so crossing a course boundary stays continuous.
   const smooth=new Float32Array(66),c=Math.cos(-current.yaw*DEG),s=Math.sin(-current.yaw*DEG);for(let j=0;j<22;j++){const p=[];for(let i=0;i<3;i++)p[i]=worldJoints[j*3+i]*(1-a)+(blend.joints[j*3+i]+transformedCam[i]-blend.cam[i])*a;p[0]-=current.offset[0];p[1]-=current.offset[1];p[2]-=current.offset[2];smooth.set([c*p[0]-s*p[1],s*p[0]+c*p[1],p[2]],j*3);}view.body(current,smooth);if(u===1)blend=null;}
  lookYaw+=(lookTarget[0]-lookYaw)*Math.min(1,dt*12);lookPitch+=(lookTarget[1]-lookPitch)*Math.min(1,dt*12);cam[4]+=lookYaw;cam[3]-=lookPitch;
  const worldFeet=point(current,feet);if(lastFeet){const dist=Math.hypot(worldFeet[0]-lastFeet[0],worldFeet[1]-lastFeet[1])/100;state.distance+=dist;state.speed=dt>0?dist/dt:state.speed;}lastFeet=worldFeet;state.score=Math.round(state.distance)*10+state.coins*100;
  lastCam=Array.from(cam);lastJoints=worldJoints;
  if(next){next.root.visible=max-time<2;next.bodyCylinder.visible=next.bodySphere.visible=false;if(next.root.visible){current.material.uniforms.u_clip2.value.set(...next.seam.normal,next.seam.w);dynamics(next,firstRun(next)*next.data.sim_hz);}}
  if(chunks.length>2&&time>firstRun(current)+1){const old=chunks.shift();if(old!==current&&old!==next){old.dispose();state.removed++;}}
  if(!state.dead&&state.coinGoal>0&&state.coins>=state.coinGoal){state.won=true;state.action='金币收集完成 · 挑战胜利';}
  feedback.observe(current,time,!automatic,state.dead,failureKind);
  if(draw)view.render(cam,mode);return true;
 }
 function minimap(canvas){const ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height;ctx.fillStyle='#11151e';ctx.fillRect(0,0,w,h);if(!current||!lastFeet)return;
  const yaw=(rot[1]+current.yaw)*DEG,c=Math.cos(yaw),s=Math.sin(yaw),scale=2.2/100,project=p=>{const dx=p[0]-lastFeet[0],dy=p[1]-lastFeet[1];return [w/2+(-s*dx+c*dy)*scale,h*.8-(c*dx+s*dy)*scale];};
  for(const chunk of chunks){if(!chunk.root.visible)continue;ctx.strokeStyle=chunk===current?'#64758b':'#38465a';ctx.lineWidth=14;ctx.lineJoin='round';ctx.beginPath();for(let i=0;i<chunk.data.segments.length;i++){const seg=chunk.data.segments[i],a=project(point(chunk,seg.p0)),b=project(point(chunk,seg.p1));if(i===0)ctx.moveTo(...a);ctx.lineTo(...b);}ctx.stroke();}
  ctx.fillStyle='#58e4be';ctx.beginPath();ctx.moveTo(w/2,h*.8-9);ctx.lineTo(w/2-6,h*.8+5);ctx.lineTo(w/2+6,h*.8+5);ctx.fill();ctx.fillStyle='#a1adbe';ctx.font='11px sans-serif';ctx.fillText(`第 ${state.courseIndex+1} 段 · 训练集生成器`,10,18);
 }
 await reset(seed);return world;
}
