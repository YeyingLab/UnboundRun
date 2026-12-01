"""Player-facing map dialogue; validated plans are committed before they are used."""
import asyncio
import logging
import os
import time
from typing import Literal

from fastapi import APIRouter, HTTPException
import httpx
from pydantic import BaseModel, ConfigDict, Field

from .course_plan import AgentReply, Style, MapPlan, load_plan, apply_skill_operation
from .player_feedback import router as feedback_router, load_session, player_context

router = APIRouter()
router.include_router(feedback_router)
log = logging.getLogger('parkour.agent')
planning_slots = asyncio.Semaphore(2)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra='forbid')
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=12)
    plan_id: str | None = Field(default=None, pattern='^[0-9a-f]{24}$')
    seed: int = Field(default=339040960, ge=0, le=4294967295)
    index: int = Field(default=0, ge=0, le=1000000)
    style: Style = 'mediterranean'
    session_id: str | None = Field(default=None, pattern='^[0-9a-f]{32}$')
    target_event_id: str | None = Field(default=None, pattern='^[0-9a-f]{32}$')
    mode: Literal['design', 'diagnose', 'repair', 'practice'] = 'design'


class WorldAgent:
    def __init__(self, client_factory=httpx.AsyncClient):
        self.client_factory = client_factory

    @property
    def url(self):
        return os.getenv('PARKOUR_AGENT_URL', 'http://127.0.0.1:17862').rstrip('/')

    async def status(self):
        try:
            async with self.client_factory(timeout=2, trust_env=False) as client:
                response = await client.get(self.url + '/health')
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError:
            return {'status': 'offline', 'model': 'Qwen/Qwen3-VL-8B-Instruct',
                    'error': '地图助手未启动'}

    async def propose(self, payload):
        async with self.client_factory(timeout=httpx.Timeout(120, connect=5), trust_env=False) as client:
            response = await client.post(self.url + '/plan', json=payload)
            if response.status_code == 422:
                raise ValueError('Qwen3-VL output did not conform to the map-plan schema')
            if response.is_error:
                raise HTTPException(response.status_code if response.status_code in (409, 503) else 502,
                                    '地图助手暂时无法生成，请稍后重试')
            return AgentReply.model_validate(response.json())


agent = WorldAgent()


@router.get('/api/agent/status')
async def status():
    return await agent.status()


@router.post('/api/agent/chat')
async def chat(request: ChatRequest):
    from .courses import commit_plan
    started = time.perf_counter()
    try:
        current_plan = load_plan(request.plan_id) if request.plan_id else None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    session = await asyncio.to_thread(load_session, request.session_id) if request.session_id else None
    context = player_context(session) if session else {}
    target = next((e for e in session['events'] if e['event_id'] == request.target_event_id), None) if session else None
    if request.target_event_id and target is None:
        raise HTTPException(400, '找不到指定的操作记录，请先同步本次游玩')
    if request.mode != 'design' and target is None:
        target = context.get('last_failure')
        if target is None:
            raise HTTPException(400, '请先完成一次手动挑战，再选择失败动作')
    if target:
        context['selected_action'] = target
    if target and request.mode in ('repair', 'practice'):
        current_plan = plan_for_event(target, request.mode)
    payload = {'message': request.message, 'history': [entry.model_dump() for entry in request.history],
               'current_plan': current_plan, 'style': request.style, 'feedback': '',
               'player_context': context, 'mode': request.mode}
    async with planning_slots:
        for attempt in range(2):
            try:
                proposed = await agent.propose(payload)
                if request.mode == 'diagnose' and proposed.operation != 'explain':
                    raise ValueError('诊断只允许 explain，不得生成或修改地图')
                if request.mode in ('repair', 'practice') and proposed.operation != {'repair': 'edit', 'practice': 'practice'}[request.mode]:
                    raise ValueError(f'{request.mode} 必须返回对应的局部操作，不得返回完整替换计划')
                selected = target
                if proposed.source_event_id:
                    selected = next((e for e in (session['events'] if session else []) if e['event_id'] == proposed.source_event_id), None)
                    if selected is None or (target and selected['event_id'] != target['event_id']):
                        raise ValueError('引用的历史动作不属于当前会话或与选择不一致')
                base = plan_for_event(selected, proposed.operation) if selected and proposed.operation in ('edit', 'practice') else current_plan
                plan, changes = apply_skill_operation(proposed, base, selected['skill_id'] if selected else None)
                if plan is None:
                    return {'reply': proposed.reply, 'plan_id': None, 'plan': None,
                            'operation': proposed.operation, 'player_context': context}
                plan_id, episode = await commit_plan(plan, request.seed, request.index)
                return {'reply': proposed.reply, 'plan_id': plan_id, 'plan': plan,
                        'operation': proposed.operation, 'changes': changes,
                        'target_skill_id': selected['skill_id'] if selected else proposed.target_skill_id,
                        'player_context': context,
                        'validated_index': request.index, 'duration_s': episode['duration_s'],
                        'validation': episode['info']['validation'],
                        'elapsed_seconds': time.perf_counter() - started}
            except (ValueError, KeyError, TypeError) as exc:
                log.info('Plan validation failed (attempt %s): %s', attempt + 1, exc)
                payload['feedback'] = f'The previous plan could not be compiled: {str(exc)[:1500]}. Return a corrected complete plan.'
                if 'plan' in locals():
                    payload['current_plan'] = plan
            except httpx.HTTPError as exc:
                raise HTTPException(502, '无法连接地图助手，请检查 Qwen3-VL 服务是否启动') from exc
    raise HTTPException(422, '地图计划未通过几何或轨迹检查，请简化转弯或动作组合后重试')


def plan_for_event(event, mode):
    if event['plan_id']:
        return load_plan(event['plan_id'])
    if mode in ('repair', 'edit'):
        raise HTTPException(400, '随机地图可以分析失败或提取动作练习；保留其他动作的局部修改需要先创建定制地图')
    return MapPlan(style=event['style'], segments=[{'id': event['skill_id'], 'action': event['action']}]).model_dump(exclude_none=True)
