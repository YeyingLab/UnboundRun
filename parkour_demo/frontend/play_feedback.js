// Simulation time keeps network pauses out of input-timing measurements.
export const inputWindow=segment=>({early:segment.input_early_s??.85,late:segment.input_late_s??.12});
const uid=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),n=>n.toString(16).padStart(2,'0')).join('');

export class PlayFeedback{
 constructor(){
  try{const saved=sessionStorage.getItem('parkour_player_session');this.sessionId=/^[0-9a-f]{32}$/.test(saved)?saved:uid();sessionStorage.setItem('parkour_player_session',this.sessionId);}catch{this.sessionId=uid();}
  this.pending=[];this.recent=[];this.newAttempt();
 }
 newAttempt(){this.attemptId=uid();this.inputs=[];this.completed=new Set();this.failed=new Set();this.bound='';this.previous=0;}
 bind(course){const key=`${course.data.run_seed}:${course.index}:${course.data.plan_id||''}`;if(key!==this.bound){this.inputs=[];this.completed.clear();this.failed.clear();this.bound=key;this.previous=0;}}
 input(code,t,course){this.bind(course);this.inputs.push({code,t});if(this.inputs.length>64)this.inputs.shift();}
 observe(course,t,manual,dead=false,failure='other'){
  this.bind(course);const skills=course.data.info.skills||[];
  if(!manual){this.previous=t;return;}
  const record=(skill,outcome)=>{
   const key=`${this.bound}:${skill.segment_index}`;
   if(this.completed.has(key)&&(outcome!=='failed'||this.failed.has(key)))return;
   if(outcome==='failed')this.failed.add(key);
   this.completed.add(key);
   const event={event_id:uid(),attempt_id:this.attemptId,seed:course.data.run_seed,index:course.index,
    style:course.data.style,plan_id:course.data.plan_id||null,segment_index:skill.segment_index,
    at_s:t,outcome,failure:outcome==='failed'?failure:'other',mode:'manual',
    inputs:this.inputs.filter(input=>input.t>=skill.t0-2&&input.t<=t).slice(-24)};
   this.pending.push(event);
   this.recent=this.recent.filter(e=>!(e.attempt_id===event.attempt_id&&e.index===event.index&&e.segment_index===event.segment_index));
   this.recent.push({...event,skill_id:skill.id,action:skill.action,ordinal:skill.ordinal,action_ordinal:skill.action_ordinal});
   if(this.pending.length>256)this.pending.shift();if(this.recent.length>32)this.recent.shift();
  };
  for(const skill of skills){
   if(skill.t0+skill.duration_s>this.previous&&t>=skill.t0+skill.duration_s&&!dead)record(skill,'success');
  }
  if(dead){
   const landed=[...skills].reverse().find(s=>t>=s.t0+s.duration_s&&t<s.t0+s.duration_s+.5);
   const active=skills.find(s=>t>=s.t0&&t<s.t0+s.duration_s)||landed||skills.find(s=>s.t0>t);
   if(active)record(active,'failed');
  }
  this.previous=t;
 }
 acknowledge(ids){const accepted=new Set(ids);this.pending=this.pending.filter(event=>!accepted.has(event.event_id));}
 get lastFailure(){return [...this.recent].reverse().find(event=>event.outcome==='failed')||null;}
}
