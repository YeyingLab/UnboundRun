"""Persist manual-play evidence and derive diagnoses from engine action timings."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
from typing import Literal

from fastapi import APIRouter, HTTPException, Path as PathParameter
from pydantic import BaseModel, ConfigDict, Field

from .config import path, ROOT
from .course_plan import Style

router = APIRouter()
store_lock = asyncio.Lock()
JUMPS = {'gap_jump', 'long_jump', 'vault', 'climb', 'wall_run'}
DIAGNOSES = {
    'success': '动作已完成', 'too_early': '按键早于这个动作的有效时间窗',
    'wrong_key': '记录到了另一类动作的按键，缺少本动作所需按键',
    'missed_window': '有效时间窗内没有所需按键；仅凭这些记录不能区分未操作和反应偏晚',
    'collision': '客户端报告碰撞；按键时间不足以单独解释这次失败',
    'interrupted': '动作被中断，现有记录不足以确定原因',
}


class InputSample(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    code: Literal['KeyW', 'Space', 'KeyS', 'KeyA', 'KeyD']
    t: float = Field(ge=0, le=600)


class ActionRecord(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    event_id: str = Field(pattern='^[0-9a-f]{32}$')
    attempt_id: str = Field(pattern='^[0-9a-f]{32}$')
    seed: int = Field(ge=0, le=4294967295)
    index: int = Field(ge=0, le=1000000)
    style: Style
    plan_id: str | None = Field(default=None, pattern='^[0-9a-f]{24}$')
    segment_index: int = Field(ge=0, le=500)
    at_s: float = Field(ge=0, le=600)
    outcome: Literal['success', 'failed']
    failure: Literal['timing', 'collision', 'other'] = 'other'
    inputs: list[InputSample] = Field(default_factory=list, max_length=24)
    mode: Literal['manual'] = 'manual'


class FeedbackBatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    session_id: str = Field(pattern='^[0-9a-f]{32}$')
    records: list[ActionRecord] = Field(min_length=1, max_length=64)


def session_path(session_id):
    if len(session_id) != 32 or any(c not in '0123456789abcdef' for c in session_id):
        raise ValueError('游玩会话标识无效')
    return path('PARKOUR_AGENT_SESSION_DIR', ROOT / 'parkour_demo/artifacts/agent/sessions') / f'{session_id}.json'


def load_session(session_id):
    try:
        return json.loads(session_path(session_id).read_text())
    except FileNotFoundError:
        return {'session_id': session_id, 'events': [], 'seen': [], 'profile': {}}


def save_session(data):
    target = session_path(data['session_id'])
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, mode='w', delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(data, handle, ensure_ascii=False)
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def player_context(data):
    return {'session_id': data['session_id'], 'profile': data['profile'],
            'recent_actions': data['events'][-8:],
            'last_failure': next((event for event in reversed(data['events']) if event['outcome'] == 'failed'), None),
            'evidence': 'client simulation inputs checked against engine timings; not a physics replay'}


def normalize_record(record, episode):
    skill = next((s for s in episode['info'].get('skills', []) if s['segment_index'] == record.segment_index), None)
    if skill is None or record.at_s > episode['duration_s'] + .1:
        raise ValueError('动作记录与关卡不一致')
    segment = episode['segments'][record.segment_index]
    if any(sample.t > record.at_s + .03 for sample in record.inputs):
        raise ValueError('按键发生在记录时间之后')
    action = skill['action']
    keys = {'KeyW', 'Space'} if action in JUMPS else {'KeyS'} if action == 'slide' else set()
    early, late = skill['input_early_s'], skill['input_late_s']
    matching = [sample.t - segment['t0'] for sample in record.inputs if sample.code in keys]
    valid = [offset for offset in matching if -early - 1e-4 <= offset <= late + 1e-4]
    offset = min(valid, key=abs) if valid else matching[-1] if matching else None
    if record.outcome == 'success':
        if record.at_s < segment['t0'] + segment['dur'] - .05 or (keys and not valid):
            raise ValueError('成功记录缺少完成时间或有效按键')
        diagnosis = 'success'
    elif record.failure == 'collision':
        diagnosis = 'collision'
    elif keys and not valid:
        if offset is not None and offset < -early:
            diagnosis = 'too_early'
        elif any(s.code in {'KeyW', 'Space', 'KeyS'} and s.code not in keys and
                 segment['t0'] - early <= s.t <= segment['t0'] + late for s in record.inputs):
            diagnosis = 'wrong_key'
        else:
            diagnosis = 'missed_window'
    else:
        diagnosis = 'interrupted'
    return {**record.model_dump(), 'skill_id': skill['id'], 'action': action,
            'ordinal': skill['ordinal'], 'action_ordinal': skill['action_ordinal'],
            'input_offset_s': round(offset, 4) if offset is not None else None,
            'window': [-early, late], 'diagnosis': diagnosis, 'explanation': DIAGNOSES[diagnosis]}


@router.post('/api/agent/feedback')
async def submit_feedback(batch: FeedbackBatch):
    from .courses import ensure_episode
    normalized = []
    try:
        for record in batch.records:
            episode = await ensure_episode(record.seed, record.index, record.style, record.plan_id or '')
            normalized.append(normalize_record(record, episode))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    async with store_lock:
        data = await asyncio.to_thread(load_session, batch.session_id)
        seen = set(data['seen'])
        for event in normalized:
            if event['event_id'] in seen:
                continue
            seen.add(event['event_id'])
            data['seen'].append(event['event_id'])
            profile = data['profile'].setdefault(event['action'], {'attempts': 0, 'successes': 0, 'failures': 0})
            identity = ('attempt_id', 'seed', 'index', 'plan_id', 'segment_index')
            previous = next((e for e in reversed(data['events']) if all(e[k] == event[k] for k in identity)), None)
            if previous:
                # A landing collision can arrive just after an apparent completion.
                # It corrects that attempt; reordered success reports cannot undo it.
                if previous['outcome'] == 'failed' or event['outcome'] == 'success':
                    continue
                profile['successes'] -= 1
                data['events'].remove(previous)
            else:
                profile['attempts'] += 1
            data['events'].append(event)
            profile['successes' if event['outcome'] == 'success' else 'failures'] += 1
        data['events'] = data['events'][-128:]
        data['seen'] = data['seen'][-4096:]
        await asyncio.to_thread(save_session, data)
    return {'accepted': [record.event_id for record in batch.records], **player_context(data)}


@router.get('/api/agent/feedback/{session_id}')
async def feedback(session_id: str = PathParameter(pattern='^[0-9a-f]{32}$')):
    return player_context(await asyncio.to_thread(load_session, session_id))
