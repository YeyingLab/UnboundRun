import {createWorld} from './world.js';
import {mountWorldAgent} from './world_agent.js';
const $=id=>document.getElementById(id),FPS=40,MAX_INFLIGHT=8,MAX_PLAYBACK=12;
const profiles={fast:[448,256],native:[832,480]};
const themes={golden:'黄金时刻的写实屋顶跑酷，温暖夕阳，砖石建筑，屋顶水箱、空调与金属栏杆，远处城市天际线。保持输入白模的屋顶、障碍和透视。',cyber:'赛博朋克霓虹雨夜屋顶，青色和品红色灯光、潮湿金属屋顶、未来城市天际线，曝光充足，结构清晰。',underwater:'深海遗城屋顶，蓝绿色海水，珊瑚与生物荧光，清晰的建筑、平台和障碍，曝光充足。',oil:'厚涂油画风格的屋顶跑酷，清晰的笔触与丰富色彩，温暖城市、层次分明的屋顶建筑和障碍。'};
const ctx=$('output').getContext('2d',{alpha:false}),whiteCtx=$('scene').getContext('2d',{alpha:false});
$('output').width=profiles[$('profile').value][0];$('output').height=profiles[$('profile').value][1];
$('resolution').textContent=`${profiles[$('profile').value].join(' × ')} · 目标 40 FPS`;
const worker=new Worker('/video_worker.js',{type:'module'});
$('prompt').value=themes.golden;
let mapPlanning=false;
let running=false,starting=false,stopping=false,prepared=false,firstData=null,anchor=null,ws=null,status=null;
let partial=[],pending=[],inflight=0,sent=[],playback=[],received=0,captured=0,actualDrawn=0,timer=null;
let videoGeneration=0,stopSent=false,firstPlaying=false,startedAt=0,lastPlay=0,lastHud=0,lastReport=0,previewGeneration=0;
let samples=[],reports=[],latestMetrics={},paintEvents=[],longTasks=0,maxLongTask=0,lastRates={sample:0,receive:0,display:0};
const durations={control:[],rtt:[],decode:[],draw:[]},pauses={inflight:0,playback:0,map:0};
let whiteBitmap=null,decodingGroups=0,roundResult=null,completion=null,victoryShown=false,streamError=null;
function observe(name,ms){const a=durations[name];a.push(ms);if(a.length>120)a.shift();}
function mean(name){const a=durations[name];return a.length?a.reduce((s,x)=>s+x,0)/a.length:0;}
try{new PerformanceObserver(list=>{for(const entry of list.getEntries()){longTasks++;maxLongTask=Math.max(maxLongTask,entry.duration);}}).observe({type:'longtask',buffered:false});}catch{}
function message(text){$('message').textContent=text;}
function overlay(show,title='',text='',busy=false){$('overlay').classList.toggle('victory',show&&victoryShown);$('playAgain').hidden=!(show&&victoryShown);$('overlay').hidden=!show;if(title)$('overlayTitle').textContent=title;if(text)$('overlayText').textContent=text;$('spinner').hidden=!busy;}
function controls(disabled){for(const id of ['coinGoal','mode','theme','architecture','seed','randomSeed','profile','prompt','firstInput','neural','start'])$(id).disabled=disabled||mapPlanning||(id==='neural'&&status?.status==='whitebox_only');}
function invalidate(){prepared=false;firstData=null;anchor=null;}
function clearPlayback(){for(const f of playback)f.close();playback=[];}
function drawWhite(){ctx.drawImage($('scene'),0,0,$('output').width,$('output').height);}
async function json(response){const body=await response.json();if(!response.ok)throw Error(body.detail||'服务请求失败');return body;}
async function bitmap(src){return createImageBitmap(await(await fetch(src)).blob());}
async function show(src){const image=await bitmap(src);ctx.drawImage(image,0,0,$('output').width,$('output').height);image.close();}
async function preview(){
 const generation=++previewGeneration;
 const j=await json(await fetch('/api/whitebox/frame',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({profile:$('profile').value,pose:world.snapshot()})}));
 if(generation!==previewGeneration)return;
 const image=await bitmap(j.image);if(generation!==previewGeneration){image.close();return;}
 whiteCtx.drawImage(image,0,0,$('scene').width,$('scene').height);image.close();anchor=j.image;drawWhite();
}
controls(true);
const world=await createWorld($('scene'),832,480,Number($('seed').value),{remote:true});
$('scene').width=320;$('scene').height=185;
const mapAssistant=mountWorldAgent({world,getBusy:()=>starting||stopping,getRunning:()=>running,
 onPending(value){mapPlanning=value;controls(running||starting||stopping);},
 async onPlan(result){if(running&&world.state.dead)await stop();while(starting||stopping)await new Promise(resolve=>setTimeout(resolve,50));world.setPlan(result.plan_id,result.plan.style);$('architecture').value=result.plan.style;$('seedLabel').textContent='AI 定制地图';if(!running)await reset();},
 async onRandom(){world.setPlan('');$('seedLabel').textContent='可复现随机地图';if(!running)await reset();}
});
async function reset(){controls(true);roundResult=completion=null;victoryShown=false;streamError=null;invalidate();clearPlayback();overlay(true,'正在生成屋顶','按训练集规则生成第一人称场景…',true);
 try{await world.reset(Number($('seed').value),$('architecture').value);await preview();overlay(true,'第一人称屋顶跑酷','选择风格，生成首帧，开始奔跑。');message('地图已生成 · W 跳跃，S 下滑，A / D 换道');}
 catch(e){message(e.message);overlay(true,'关卡生成失败',e.message);}finally{controls(false);}}
$('randomSeed').onclick=()=>{$('seed').value=crypto.getRandomValues(new Uint32Array(1))[0];reset();};$('seed').onchange=reset;$('architecture').onchange=()=>{world.setPlan('');$('seedLabel').textContent='可复现随机地图';reset();};
$('theme').onchange=()=>{$('prompt').value=themes[$('theme').value];invalidate();};$('prompt').oninput=()=>{prepared=false;firstData=null;};
$('profile').onchange=async()=>{const [w,h]=profiles[$('profile').value];world.resize(w,h);$('scene').width=320;$('scene').height=Math.round(320*h/w);$('output').width=w;$('output').height=h;$('resolution').textContent=`${w} × ${h} · 目标 40 FPS`;invalidate();controls(true);try{await preview();}catch(e){message(e.message);}finally{controls(false);}};
$('firstInput').onchange=async e=>{try{const file=e.target.files[0];if(!file)return;if(file.size>12*1024*1024)throw Error('首帧请控制在 12 MB 以内');firstData=await new Promise((r,j)=>{const f=new FileReader();f.onload=()=>r(f.result);f.onerror=j;f.readAsDataURL(file);});await show(firstData);prepared=true;$('firstPreview').src=firstData;$('firstPreview').hidden=false;$('referenceEmpty').hidden=true;overlay(false);message('风格首帧已上传，点击开始。');}catch(e){message(e.message);prepared=false;}};
function key(code){if(!running)return;world.action(code);document.querySelectorAll('kbd').forEach(n=>{if(n.textContent===code.replace('Key','')){n.classList.add('active');setTimeout(()=>n.classList.remove('active'),180);}});}
window.addEventListener('keydown',e=>{if(['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName))return;if(['KeyW','KeyA','KeyS','KeyD','Space','KeyR'].includes(e.code)){e.preventDefault();if(e.code==='KeyR')retry();else if(!e.repeat)key(e.code);}});
document.querySelectorAll('[data-key]').forEach(b=>b.onpointerdown=e=>{e.preventDefault();key(b.dataset.key);});
for(const canvas of [$('scene'),$('output')]){let pointer=null,lastPoint=null;canvas.addEventListener('pointerdown',e=>{if(!running)return;pointer=e.pointerId;lastPoint=[e.clientX,e.clientY];canvas.setPointerCapture(pointer);});canvas.addEventListener('pointermove',e=>{if(e.pointerId!==pointer||!lastPoint)return;world.look(e.clientX-lastPoint[0],e.clientY-lastPoint[1]);lastPoint=[e.clientX,e.clientY];});for(const type of ['pointerup','pointercancel'])canvas.addEventListener(type,()=>{pointer=null;lastPoint=null;});}
function flush(){while(inflight<MAX_INFLIGHT&&pending.length&&ws?.readyState===WebSocket.OPEN){const group=pending.shift();sent.push(performance.now());inflight++;ws.send(JSON.stringify({type:'poses',frames:group}));}}
function finishIfReady(){if(stopping&&!stopSent&&!partial.length&&!pending.length&&!inflight&&ws?.readyState===WebSocket.OPEN){stopSent=true;ws.send(JSON.stringify({type:'stop',result:roundResult}));}}
function capture(){
 if(!running||stopping)return;
 if(playback.length>=MAX_PLAYBACK){pauses.playback++;return;}
 if(inflight>=MAX_INFLIGHT&&pending.length){pauses.inflight++;return;}
 const start=performance.now();if(!world.update(1/FPS,$('mode').value==='auto',Number($('speed').value),false)){pauses.map++;if(world.state.dead)message(world.state.action);return;}
 partial.push(world.snapshot());captured++;observe('control',performance.now()-start);
 if(partial.length===4){pending.push(partial);partial=[];flush();}
 if(world.state.won)stop();
}
function begin(){
 world.startChallenge(Number($('coinGoal').value));roundResult=completion=null;victoryShown=false;streamError=null;decodingGroups=0;
 running=true;starting=false;stopping=false;stopSent=false;captured=received=actualDrawn=inflight=0;sent=[];partial=[];pending=[];clearPlayback();
 samples=[];reports=[];paintEvents=[];for(const a of Object.values(durations))a.length=0;for(const k of Object.keys(pauses))pauses[k]=0;longTasks=maxLongTask=0;firstPlaying=false;latestMetrics={};
 startedAt=performance.now();lastReport=startedAt;lastPlay=startedAt;videoGeneration++;
 samples=[{time:startedAt,captured:0,received:0,displayed:0}];
 for(const id of ['modelFps','serverFps','latency'])$(id).textContent='—';
 $('start').hidden=true;$('stop').hidden=false;$('stop').disabled=false;overlay(false);message('正在奔跑 · W 跳跃，S 下滑，A / D 换道');
 let deadline=performance.now();const tick=()=>{if(!running)return;capture();deadline+=1000/FPS;const now=performance.now();if(now-deadline>100)deadline=now;if(running)timer=setTimeout(tick,Math.max(0,deadline-now));};tick();
}
function receiveBinary(buffer){
 const view=new DataView(buffer);if(buffer.byteLength<8||view.getUint32(0)!==0x504b5632)throw Error('视频包格式错误');
 const end=8+view.getUint32(4);if(end>buffer.byteLength)throw Error('视频包不完整');const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,8,end-8)));
 const now=performance.now(),rtt=now-sent.shift();observe('rtt',rtt);inflight--;received+=meta.frame_lengths.length;latestMetrics=meta.metrics;
 flush();finishIfReady();decodingGroups++;worker.postMessage({buffer,generation:videoGeneration},[buffer]);
}
worker.onmessage=({data})=>{
 if(data.generation!==videoGeneration){for(const f of data.frames||[])f.close();data.preview?.close();return;}
 decodingGroups--;
 if(data.type==='error'){streamError=data.message;message(data.message);ws?.close();return;}
 observe('decode',data.decode_ms);playback.push(...data.frames);
 if(data.preview){whiteBitmap?.close();whiteBitmap=data.preview;}
};
worker.onerror=e=>{streamError='画面解码失败：'+e.message;decodingGroups=0;clearPlayback();message(streamError);ws?.close();};
async function onControl(j){
 if(j.type==='error'){streamError=j.message;message(j.message);ws?.close();return;}
 if(j.type==='ready'){await show('data:image/jpeg;base64,'+j.first_frame);begin();return;}
 if(j.type==='complete'){
  completion=j;
  if(!j.preview_only){$('downloads').hidden=false;$('downloads').replaceChildren();for(const [k,url]of Object.entries(j.videos)){const a=document.createElement('a');a.href=url;a.download='';a.textContent=k==='generated'?'↓ 生成视频':'↓ 白模视频';$('downloads').append(a);}const a=document.createElement('a');a.href=`/artifacts/${j.id}/session.json`;a.target='_blank';a.textContent='推理与性能记录 ↗';$('downloads').append(a);message(`已保存 ${j.frames} 帧 · ${j.duration_seconds.toFixed(2)} 秒`);}
  else message('白模演示已结束');
  maybeShowVictory();
 }
}
function clean(){running=starting=stopping=false;stopSent=false;clearTimeout(timer);const victoryPending=roundResult?.outcome==='won'&&!victoryShown&&!streamError;controls(victoryPending);$('start').hidden=false;$('stop').hidden=true;prepared=false;firstData=null;anchor=null;}
function connect(path,request){return new Promise((resolve,reject)=>{
 let control=Promise.resolve(),hasBegun=false;ws=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}${path}`);ws.binaryType='arraybuffer';
 ws.onopen=()=>ws.send(JSON.stringify(request));
 ws.onmessage=e=>{if(e.data instanceof ArrayBuffer){try{receiveBinary(e.data);}catch(error){message(error.message);ws.close();}return;}const j=JSON.parse(e.data);control=control.then(()=>onControl(j)).then(()=>{if(j.type==='ready'){hasBegun=true;resolve();}if(j.type==='error')reject(Error(j.message));}).catch(error=>{message(error.message);reject(error);ws.close();});};
 ws.onerror=()=>{if(!hasBegun)reject(Error('无法连接生成服务'));};ws.onclose=()=>{if(hasBegun&&!completion){streamError=streamError||'连接中断，本局视频未能完整保存';message(streamError);}clean();if(!victoryShown)overlay(false);maybeShowVictory();if(!hasBegun)reject(Error('连接已关闭，请重试'));};
 });}
$('start').onclick=async()=>{
 if(mapPlanning||starting||running||stopping||(roundResult?.outcome==='won'&&!victoryShown&&!streamError))return;const goal=Number($('coinGoal').value);if(!Number.isInteger(goal)||goal<1||goal>100000){message('金币目标请输入 1–100000 的整数');$('coinGoal').reportValidity();return;}starting=true;roundResult=completion=null;victoryShown=false;streamError=null;overlay(false);controls(true);$('downloads').hidden=true;previewGeneration++;
 try{
  await world.ready;if(world.state.elapsed>0||world.state.dead||world.state.won||world.state.seed!==(Number($('seed').value)>>>0)){await world.reset(Number($('seed').value),$('architecture').value);anchor=null;await preview();}
  if(!$('neural').checked){await connect('/api/whitebox/live',{type:'start',profile:$('profile').value,pose:world.snapshot()});return;}
  if(status?.status!=='ready')throw Error('GPU 模型正在预热，请稍后开始');
  if(!anchor)await preview();
  if(!prepared){overlay(true,'正在生成首帧','从当前白模视角生成风格参考图…',true);const j=await json(await fetch('/api/first-frame',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({scene:anchor,style:$('prompt').value,seed:Number($('seed').value)})}));firstData=j.image;prepared=true;$('firstPreview').src=firstData;$('firstPreview').hidden=false;$('referenceEmpty').hidden=true;await show(firstData);}
  overlay(true,'正在准备世界模型','初始化参考图和视频推理…',true);
  await connect('/api/live',{type:'start',profile:$('profile').value,first_frame:firstData,condition:anchor,seed:0,map_seed:world.state.seed,map_style:world.current.data.style,map_plan_id:world.current.data.plan_id||null,mode:$('mode').value,coin_goal:goal,render_location:status?.whitebox_render||'server',transport:'binary-images-v2',codec:'webp'});
 }catch(e){message(e.message);clean();overlay(true,'暂时无法开始',e.message);}
};
async function stop(){if(stopping||!running)return;const s=world.state;roundResult={outcome:s.won?'won':'stopped',coins:s.coins,coin_goal:s.coinGoal,score:s.score,distance:s.distance,elapsed_seconds:s.elapsed};running=false;clearTimeout(timer);stopping=true;$('stop').disabled=true;if(partial.length){while(partial.length<4)partial.push(partial.at(-1));pending.push(partial);partial=[];}flush();finishIfReady();message(s.won?`已收集 ${s.coins} / ${s.coinGoal} 枚金币，正在完成画面与保存…`:'正在完成剩余帧…');}
$('stop').onclick=stop;
function maybeShowVictory(){
 if(stopping||roundResult?.outcome!=='won'||victoryShown||(!completion&&!streamError)||(!streamError&&(decodingGroups||playback.length)))return;
 victoryShown=true;controls(false);const r=roundResult;
 const saved=streamError?streamError:completion.preview_only?'白模挑战已完成。':completion.status==='complete'?'本局视频已保存，可在下方下载。':'视频保存失败，请查看服务记录。';
 overlay(true,'挑战胜利！',`收集 ${r.coins} / ${r.coin_goal} 枚金币 · ${r.distance.toFixed(0)} 米 · ${r.elapsed_seconds.toFixed(1)} 秒。${saved}`);
 message(`挑战胜利 · 已收集 ${r.coins} 枚金币 · ${saved}`);
}
$('playAgain').onclick=()=>retry();
async function retry(){if(mapPlanning||starting||stopping||(roundResult?.outcome==='won'&&!victoryShown&&!streamError))return;if(running){await stop();if(ws?.readyState!==WebSocket.CLOSED)await new Promise(r=>ws.addEventListener('close',r,{once:true}));}await reset();$('start').click();}
function report(now){
 const sample={time:now,captured,received,displayed:actualDrawn};samples.push(sample);while(samples.length>2&&samples[1].time<now-3000)samples.shift();const first=samples[0],sec=(now-first.time)/1000;
 if(sec>0){lastRates={sample:(captured-first.captured)/sec,receive:(received-first.received)/sec,display:(actualDrawn-first.displayed)/sec};}
 const r={captured,received,displayed:actualDrawn,elapsed_seconds:(now-startedAt)/1000,rates:lastRates,control_ms:mean('control'),round_trip_ms:mean('rtt'),decode_group_ms:mean('decode'),draw_ms:mean('draw'),inflight,pending:pending.length,playback:playback.length,paused:{...pauses},long_tasks:longTasks,max_long_task_ms:maxLongTask,server:{...latestMetrics},transport:'binary-images-v2',codec:'webp',render_location:status?.whitebox_render||'server',course_index:world.state.courseIndex,map_plan_id:world.current.data.plan_id||null,distance:world.state.distance,coins:world.state.coins,coin_goal:world.state.coinGoal};
 reports.push(r);if(reports.length>600)reports.shift();
 $('actualRate').textContent=`实际采样 ${lastRates.sample.toFixed(1)} · 收到 ${lastRates.receive.toFixed(1)} · 显示 ${lastRates.display.toFixed(1)} FPS`;
 $('clientTiming').textContent=`控制 ${r.control_ms.toFixed(1)} · 解码 ${r.decode_group_ms.toFixed(1)} / 4帧 · 绘制 ${r.draw_ms.toFixed(1)} ms · 往返 ${r.round_trip_ms.toFixed(0)} ms`;
 const m=latestMetrics,renderLabel=status?.whitebox_render==='server_software'?'CPU白模':'GPU白模';$('latency').textContent=r.round_trip_ms.toFixed(0);if(!m.preview_only&&m.model_fps){$('modelFps').textContent=m.model_fps.toFixed(1);$('serverFps').textContent=(m.actual_output_fps||0).toFixed(1);$('timings').textContent=`${renderLabel} ${((m.whitebox_render_ms||0)/4).toFixed(1)} ms/帧 · 编码 ${m.encode_ms.toFixed(1)} / DiT ${m.dit_ms.toFixed(1)} / 解码 ${m.decode_ms.toFixed(1)} ms/组`;}else if(m.preview_only){$('timings').textContent=`${renderLabel} ${((m.whitebox_render_ms||0)/4).toFixed(1)} ms/帧`;}
 if(!world.state.dead&&!world.state.won&&!stopping){const hint=lastRates.display>=37?'画面流畅':pauses.playback>0&&lastRates.display<30?'客户端播放较慢，已暂停多余采样':r.round_trip_ms>650?'网络往返较长，正在缓冲':'正在连续生成';message(`${profiles[$('profile').value].join(' × ')} · ${hint}`);}
 if(ws?.readyState===WebSocket.OPEN&&!stopping)ws.send(JSON.stringify({type:'telemetry',report:r}));
 return r;
}
let lastAnimation=performance.now(),rafCount=0,rafStart=lastAnimation;
function animation(now){
 rafCount++;lastAnimation=now;
 if(playback.length&&!firstPlaying){firstPlaying=true;lastPlay=now-1000/FPS;}
 if(firstPlaying&&playback.length&&now-lastPlay>=1000/FPS-.5){const f=playback.shift(),start=performance.now();ctx.drawImage(f,0,0,$('output').width,$('output').height);f.close();observe('draw',performance.now()-start);actualDrawn++;paintEvents.push(now);if(paintEvents.length>24000)paintEvents.shift();lastPlay+=1000/FPS;if(now-lastPlay>150)lastPlay=now;}
 if(whiteBitmap){whiteCtx.drawImage(whiteBitmap,0,0,$('scene').width,$('scene').height);whiteBitmap.close();whiteBitmap=null;}
 if(now-lastHud>100){lastHud=now;world.minimap($('minimap'));const s=world.state;$('score').textContent=s.score;$('distance').textContent=s.distance.toFixed(0)+' m';$('coins').textContent=s.coins;$('chunks').textContent=world.segments.length;$('action').textContent=s.action;const goal=s.coinGoal||Number($('coinGoal').value)||50;$('coinProgress').textContent=`${s.coins} / ${goal}`;$('coinBar').max=goal;$('coinBar').value=Math.min(s.coins,goal);$('hudStats').textContent=`${s.distance.toFixed(0)} m · 金币 ${s.coins} / ${goal}`;}
 if(now-rafStart>=1000){$('renderFps').textContent=(rafCount*1000/(now-rafStart)).toFixed(0);rafCount=0;rafStart=now;}
 if(running&&now-lastReport>=1000){lastReport=now;report(now);}
 maybeShowVictory();
 requestAnimationFrame(animation);
}
async function poll(){try{status=await json(await fetch('/api/status'));for(const option of $('profile').options){option.disabled=!Object.hasOwn(status.profiles,option.value);}if(status.status==='whitebox_only'){$('neural').checked=false;$('neural').disabled=true;}$('connection').textContent=status.status==='ready'?'● GPU · 已连接':status.status==='whitebox_only'?'● 白模服务在线':status.status==='failed'?'● GPU 加载失败':'● GPU 预热中';$('modelState').textContent=status.status==='ready'?(status.busy?'视频会话运行中':'生成服务在线'):status.status==='whitebox_only'?'白模模式 · 未加载视频模型':'模型准备中…';if(starting&&status.image_generator?.busy&&status.image_generator.progress_step)$('overlayText').textContent=`正在生成风格首帧 · ${status.image_generator.progress_step} / 8 步`;}catch{$('connection').textContent='● 服务未连接';}}
window.parkour={world,assistant:mapAssistant,get running(){return running;},get result(){return roundResult?{...roundResult}:null;},get prepared(){return prepared;},get status(){return status;},get performance(){return {startedAt,reports:reports.slice(),paintEvents:paintEvents.slice(),rates:lastRates,captured,received,displayed:actualDrawn};},stop,retry};
$('downloadPerformance').onclick=()=>{const blob=new Blob([JSON.stringify(window.parkour.performance,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='parkour-performance.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
requestAnimationFrame(animation);await poll();setInterval(poll,2500);controls(true);try{await preview();overlay(true,'第一人称屋顶跑酷','选择风格，生成首帧，开始奔跑。');message('地图已生成 · 选择风格后开始');}catch(e){message(e.message);overlay(true,'白模服务暂未就绪',e.message);}finally{controls(false);}
