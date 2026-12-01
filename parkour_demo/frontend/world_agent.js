// Map design and coaching share persisted, engine-checked manual-play evidence.
const labels={run:'平跑',gap_jump:'跨平台跳',long_jump:'远跳',vault:'翻越',slide:'滑铲',climb:'攀爬',wall_run:'墙跑',balance:'独木桥',turn_left:'左转',turn_right:'右转'};
const fields={approach_m:'助跑距离',gap_m:'跳距',recovery_s:'动作后恢复',input_early_s:'提前按键容错',input_late_s:'延后按键容错',angle_degrees:'转角'};

export function mountWorldAgent({world,getBusy,getRunning,onPlan,onRandom,onPending}){
 const $=id=>document.getElementById(id),history=[];
 let pending=false,syncPromise=null,context={profile:{},recent_actions:[]},seenFailure=null;
 function append(role,text){
  const item=document.createElement('p');item.className=`agent-message ${role}`;
  const who=document.createElement('b');who.textContent=role==='user'?'你':'地图助手';
  const content=document.createElement('span');content.textContent=text;item.append(who,content);$('agentMessages').append(item);
  while($('agentMessages').children.length>20)$('agentMessages').firstElementChild.remove();
  $('agentMessages').scrollTop=$('agentMessages').scrollHeight;
 }
 function selected(){return context.recent_actions.find(e=>e.event_id===$('feedbackTarget').value)||
  (context.last_failure?.event_id===$('feedbackTarget').value?context.last_failure:null);}
 function buttons(){const event=selected();for(const id of ['coachDiagnose','coachPractice'])$(id).disabled=pending||!event;
  $('coachRepair').disabled=pending||!event?.plan_id;}
 function renderFeedback(){
  const before=$('feedbackTarget').value,events=[...context.recent_actions].reverse();
  if(context.last_failure&&!events.some(e=>e.event_id===context.last_failure.event_id))events.push(context.last_failure);
  $('feedbackTarget').replaceChildren();
  if(!events.length){const option=document.createElement('option');option.textContent='尚无手动操作记录';option.value='';$('feedbackTarget').append(option);}
  for(const event of events){const option=document.createElement('option');option.value=event.event_id;
   option.textContent=`第${event.action_ordinal}个${labels[event.action]} · ${event.outcome==='success'?'完成':'失败'} · 第${event.index+1}段`;$('feedbackTarget').append(option);}
  if(context.last_failure?.event_id!==seenFailure&&context.last_failure){$('feedbackTarget').value=context.last_failure.event_id;seenFailure=context.last_failure.event_id;}
  else if(events.some(e=>e.event_id===before))$('feedbackTarget').value=before;
  const stats=Object.entries(context.profile).map(([action,p])=>`${labels[action]} ${p.successes}/${p.attempts}`).join(' · ');
  $('playerSummary').textContent=stats?`手动完成/尝试：${stats}`:'手动挑战后，这里会显示动作完成情况。自动演示不计入。';
  const failure=context.last_failure;$('playerFailure').textContent=failure?`最近失败：第${failure.action_ordinal}个${labels[failure.action]}。${failure.explanation}`:'';
  $('playerFailure').classList.toggle('failed',!!failure);buttons();
 }
 async function syncFeedback(){
  if(syncPromise)return syncPromise;
  syncPromise=(async()=>{
   while(world.feedback.pending.length){
    const records=world.feedback.pending.slice(0,64);
    const response=await fetch('/api/agent/feedback',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({session_id:world.feedback.sessionId,records})});
    const result=await response.json();if(!response.ok)throw Error(typeof result.detail==='string'?result.detail:'操作记录同步失败');
    world.feedback.acknowledge(result.accepted);context=result;renderFeedback();
   }
   return context;
  })();
  try{return await syncPromise;}finally{syncPromise=null;}
 }
 async function restoreFeedback(){try{const response=await fetch(`/api/agent/feedback/${world.feedback.sessionId}`);if(response.ok){const restored=await response.json();if(!world.feedback.recent.length){context=restored;renderFeedback();}}}catch{}}
 function setPending(value){pending=value;onPending(value);$('agentSend').disabled=value;$('agentRandom').disabled=value;$('agentPrompt').disabled=value;buttons();}
 async function poll(){try{const response=await fetch('/api/agent/status'),state=await response.json();
  $('agentStatus').textContent=state.status==='ready'?(state.busy?'处理中':'在线'):state.status==='loading'?'加载中':state.status==='failed'?'加载失败':'未连接';
  $('agentStatus').classList.toggle('online',state.status==='ready');}catch{$('agentStatus').textContent='未连接';}}
 async function ask(message,mode='design',eventId=null){
  if(pending)return;if(getBusy()){append('assistant','请等当前启动或保存完成后再发送要求。');return;}
  append('user',message);setPending(true);$('agentProgress').textContent=mode==='diagnose'?'正在结合操作记录分析…':'正在设计并检查地图…';
  try{
   await syncFeedback();
   const response=await fetch('/api/agent/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
    message,mode,session_id:world.feedback.sessionId,target_event_id:eventId,history:history.slice(-12),
    plan_id:world.planId||null,seed:world.state.seed,index:getRunning()&&!world.state.dead?world.current.index+2:0,style:world.current.data.style
   })});
   const result=await response.json();if(!response.ok)throw Error(typeof result.detail==='string'?result.detail:'地图要求格式无效，请重新描述');
   if(result.plan){
    const queued=getRunning()&&!world.state.dead;await onPlan(result);
    const route=result.plan.segments.map(s=>`${labels[s.action]}${s.gap_m?` ${s.gap_m}米`:''}${s.recovery_s?`（恢复${s.recovery_s}秒）`:''}`).join(' → ');
    const changes=(result.changes||[]).map(c=>`${fields[c.field]||c.field}：${c.before??'默认'} → ${c.after}`).join('；');
    $('agentPlan').textContent=route+(changes?'\n本次调整：'+changes:'');$('agentPlan').hidden=false;
    $('agentProgress').textContent=queued?'已安排后续地图段':result.operation==='practice'?'练习地图已准备，点击开始继续':'白模地图已更新，可以开始挑战';
   }else $('agentProgress').textContent='分析完成，地图保持当前状态';
   append('assistant',result.reply);history.push({role:'user',content:message},{role:'assistant',content:result.reply});
   if(history.length>12)history.splice(0,history.length-12);$('agentPrompt').value='';
  }catch(error){append('assistant',error.message);$('agentProgress').textContent='请求未完成，请重试';}
  finally{setPending(false);poll();}
 }
 $('agentForm').addEventListener('submit',event=>{event.preventDefault();const message=$('agentPrompt').value.trim();if(message)ask(message);});
 $('feedbackTarget').onchange=buttons;
 $('coachDiagnose').onclick=()=>{const event=selected();if(event)ask('分析这次操作，依据记录解释原因并给我建议，先不要改地图。','diagnose',event.event_id);};
 $('coachRepair').onclick=()=>{const event=selected();if(event)ask('把刚才选中的动作改简单一点，增加准备时间和按键容错，其他动作及其参数全部保留。','repair',event.event_id);};
 $('coachPractice').onclick=()=>{const event=selected();if(event)ask('针对刚才选中的动作生成三次练习，多给一点准备时间和按键容错。','practice',event.event_id);};
 $('agentRandom').onclick=async()=>{if(pending||getBusy())return;setPending(true);try{await onRandom();history.length=0;$('agentPlan').hidden=true;
  $('agentProgress').textContent=getRunning()?'后续地图恢复随机生成':'已恢复随机地图';}catch(error){append('assistant',error.message);}finally{setPending(false);}};
 document.querySelectorAll('[data-map-request]').forEach(button=>button.onclick=()=>{$('agentPrompt').value=button.dataset.mapRequest;$('agentPrompt').focus();});
 $('agentPrompt').addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();$('agentForm').requestSubmit();}});
 poll();restoreFeedback();setInterval(poll,5000);setInterval(()=>syncFeedback().catch(()=>{$('playerSummary').textContent='操作记录暂未同步，将自动重试。';}),2000);
 return {syncFeedback,get pending(){return pending;},get context(){return context;}};
}
