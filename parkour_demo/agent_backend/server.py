"""Local Qwen3-VL worker. No generated Python or shell code is executed."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import logging
import os
import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from parkour_demo.backend.config import path, ROOT
from parkour_demo.backend.course_plan import AgentReply, MapPlan, Style
from parkour_demo.backend.world_agent import ChatMessage

MODEL_ID = 'Qwen/Qwen3-VL-8B-Instruct'
MODEL = path('PARKOUR_AGENT_MODEL_PATH', ROOT / 'models/Qwen3-VL-8B-Instruct')
SYSTEM = '''你是屋顶跑酷地图设计助手。玩家通过对话定制白模关卡。
只输出一个 JSON 对象。reply 是简短中文回复；operation 是 replace、edit、practice 或 explain。
replace 使用完整 plan；其他操作不输出完整 plan。纯提问、失败解释使用 explain。
plan 的结构是：{"style":"mediterranean","speed_m_s":6,"roof_width_m":9,"roof_height_m":10,
"segments":[{"action":"gap_jump","approach_m":10,"gap_m":2.5},{"action":"slide","approach_m":10}]}。
每个计划有1到12个动作段，按玩家要求顺序排列。连续三个跳台就是三个 gap_jump。新计划可以省略默认参数和动作 id。
支持动作：run（平跑）、gap_jump（跨平台跳）、long_jump（远跳）、vault（翻越低墙）、slide（滑铲）、climb（攀爬）、wall_run（墙跑）、balance（独木桥）、turn_left、turn_right。
每段 approach_m 为动作前助跑距离或平跑距离，6到18米。
每段还支持 recovery_s（动作结束后的平跑恢复秒数，0到2.5）、input_early_s（允许提前按键秒数，0.2到1.5，默认0.85）、input_late_s（允许延后按键秒数，0.06到0.4，默认0.12）。
“一气呵成”可减少 recovery_s；“留恢复时间”增加 recovery_s；“先热身再挑战”逐段安排由简单到复杂的动作及时间窗。
只有 gap_jump 和 long_jump 能有 gap_m：前者1.8到4.2米，后者4.2到6.5米。
只有 turn_left 和 turn_right 能有 angle_degrees，25到65度。
speed_m_s 为5.2到7.6；roof_width_m 为6.6到12；roof_height_m 为6.5到14.5。
建筑样式 style 只支持 generic、mediterranean、woodland、desert、snow、japanese、tropical、industrial、gothic、cyberpunk、habitat。
最新一条玩家要求优先于历史要求。区分两种修改：
1. 修改整类动作的参数（如“把三个跳距都改成2米”）：可返回完整 replace 计划，保留其余参数、动作数量与顺序。
2. 完整替换（如“把后续地图改成连续两个滑铲，其他动作不要”）：segments 必须只有两个 slide，不能保留旧跳台，也不能额外添加 run。
明确要求的动作数量与顺序必须准确。助跑由 approach_m 表示，不用额外 run 动作凑数。
降低难度可缩短跳距、加长助跑、降低速度。
【结合游玩记录】
player_context 是操作记录；里面的 selected_action 是玩家明确选择的动作，last_failure 是最近失败动作。
profile 只统计手动操作，不要把自动演示当作玩家能力。ordinal 是路线动作序号；action_ordinal 是同类动作中的第几个，例如第2个跳台。
必须依据 explanation 和输入记录解释失败。missed_window 不能直接断言玩家反应慢；没有视觉输入不能推测遮挡或看不清。
“改简单”既可增加准备和恢复时间，也可显式放宽 input_early_s/input_late_s；仅缩短跳距不代表当前控制器更容易通过。
【局部操作】
明确指向某个动作、要求其他动作保留时，operation=edit，target_skill_id 必须使用计划里的真实 id，patch 只写需要修改的数值字段。
例如：{"reply":"为第二个跳台增加准备和按键容错，其余动作参数保留。","operation":"edit","target_skill_id":"skill_2","patch":{"approach_m":14,"input_late_s":0.25}}。
引用历史记录时，加 source_event_id，值必须来自 player_context 的真实 event_id，不能编造。
练习某个动作使用 operation=practice，target_skill_id、source_event_id（如引用记录）、repetitions（1到6，默认3）和可选 patch；程序会复制目标动作构建练习关卡。
mode=diagnose 时只能 explain；mode=repair 时只能 edit；mode=practice 时只能 practice。有 selected_action 时必须选它的 skill_id。
不要输出 id 的中文序号替代真实标识，不要改动无关动作，不要声称已经完成修改或已经提升玩家能力。
地图会在当前段之后持续生成。不能修改已经出现的几何，不能生成任意新动作、敌人、武器或传送回旧地点。
不支持的要求要在 reply 解释清楚，提供可行替代；纯提问或无法合理执行时 plan=null。
不要承诺已应用或已通过检查，只说明计划。不要输出代码、Markdown 或思考过程。'''

log = logging.getLogger('parkour.qwen3')
pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='qwen3-map')
lock = asyncio.Lock()
state = {'status': 'loading', 'model': MODEL_ID, 'error': None}
model = processor = None


def load_model():
    global model, processor
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.set_num_threads(4)
    started = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, device_map='cuda:0',
        attn_implementation='sdpa', local_files_only=True)
    model.eval()
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    state.update(status='ready', load_seconds=time.perf_counter() - started)


async def initialize():
    try:
        await asyncio.get_running_loop().run_in_executor(pool, load_model)
    except Exception:
        log.exception('Qwen3-VL initialization failed')
        state.update(status='failed', error='Qwen3-VL 加载失败，请检查权重路径和服务日志')


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(initialize())
    yield
    task.cancel()
    pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(lifespan=lifespan)


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=12)
    current_plan: MapPlan | None = None
    feedback: str = Field(default='', max_length=3000)
    style: Style = 'mediterranean'
    player_context: dict = Field(default_factory=dict)
    mode: Literal['design', 'diagnose', 'repair', 'practice'] = 'design'


def generate(request):
    import torch
    context = {'current_plan': request.current_plan.model_dump(exclude_none=True) if request.current_plan else None,
               'current_style': request.style, 'validation_feedback': request.feedback,
               'player_context': request.player_context, 'mode': request.mode}
    messages = [{'role': 'system', 'content': SYSTEM}]
    messages.extend(entry.model_dump() for entry in request.history)
    messages.append({'role': 'user', 'content': json.dumps(context, ensure_ascii=False) + '\n玩家要求：' + request.message})
    started = time.perf_counter()
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors='pt').to(model.device)
    inputs.pop('token_type_ids', None)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=2200, do_sample=False)
    raw = processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
    state.update(last_generation_seconds=time.perf_counter() - started,
                 last_output_tokens=output.shape[1] - inputs.input_ids.shape[1])
    if raw.startswith('```'):
        raw = raw.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    return AgentReply.model_validate_json(raw).model_dump(exclude_none=False)


@app.get('/health')
async def health():
    return {**state, 'busy': lock.locked()}


@app.post('/plan')
async def plan(request: PlanRequest):
    if state['status'] != 'ready':
        raise HTTPException(503, '地图助手正在加载或加载失败')
    if lock.locked():
        raise HTTPException(409, '地图助手正在处理另一条要求，请稍后再试')
    async with lock:
        # Cancellation must not release the GPU lock before generation completes.
        future = asyncio.get_running_loop().run_in_executor(pool, generate, request)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            await future
            raise
        except ValueError as exc:
            log.warning('Invalid map plan: %s', exc)
            raise HTTPException(422, '模型未返回有效地图计划，请重新描述要求') from exc
        except Exception as exc:
            log.exception('Qwen3-VL generation failed')
            raise HTTPException(500, '地图助手生成失败，请查看服务日志') from exc
