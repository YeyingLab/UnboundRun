"""Typed map plans and reproducible storage shared by controller and EGL renderer."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import path, ROOT

Action = Literal['run', 'gap_jump', 'long_jump', 'vault', 'slide', 'climb',
                 'wall_run', 'balance', 'turn_left', 'turn_right']
Style = Literal['generic', 'mediterranean', 'woodland', 'desert', 'snow', 'japanese',
                'tropical', 'industrial', 'gothic', 'cyberpunk', 'habitat']


class SegmentPlan(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    id: str | None = Field(default=None, pattern='^[a-z][a-z0-9_]{0,31}$')
    action: Action
    approach_m: float = Field(default=10, ge=6, le=18)
    gap_m: float | None = Field(default=None, ge=1.8, le=6.5)
    angle_degrees: float | None = Field(default=None, ge=25, le=65)
    recovery_s: float = Field(default=0, ge=0, le=2.5)
    input_early_s: float = Field(default=.85, ge=.2, le=1.5)
    input_late_s: float = Field(default=.12, ge=.06, le=.4)

    @model_validator(mode='after')
    def parameters_match_action(self):
        if self.action in ('gap_jump', 'long_jump'):
            self.gap_m = self.gap_m if self.gap_m is not None else (2.5 if self.action == 'gap_jump' else 4.5)
            low, high = (1.8, 4.2) if self.action == 'gap_jump' else (4.2, 6.5)
            if not low <= self.gap_m <= high:
                raise ValueError(f'{self.action}: gap_m must be between {low} and {high}')
        elif self.gap_m is not None:
            raise ValueError('gap_m is only supported for gap_jump and long_jump')
        if self.action in ('turn_left', 'turn_right'):
            self.angle_degrees = self.angle_degrees or 45
        elif self.angle_degrees is not None:
            raise ValueError('angle_degrees is only supported for turns')
        return self


class MapPlan(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    style: Style = 'mediterranean'
    speed_m_s: float = Field(default=6, ge=5.2, le=7.6)
    roof_width_m: float = Field(default=9, ge=6.6, le=12)
    roof_height_m: float = Field(default=10, ge=6.5, le=14.5)
    segments: list[SegmentPlan] = Field(min_length=1, max_length=12)

    @model_validator(mode='after')
    def assign_ids(self):
        occupied = {segment.id for segment in self.segments if segment.id}
        for index, segment in enumerate(self.segments):
            if segment.id is None:
                candidate = f'skill_{index + 1}'
                while candidate in occupied:
                    candidate += '_x'
                segment.id = candidate
                occupied.add(candidate)
        if len({segment.id for segment in self.segments}) != len(self.segments):
            raise ValueError('动作 ID 必须唯一')
        return self


class SkillPatch(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    approach_m: float | None = Field(default=None, ge=6, le=18)
    gap_m: float | None = Field(default=None, ge=1.8, le=6.5)
    angle_degrees: float | None = Field(default=None, ge=25, le=65)
    recovery_s: float | None = Field(default=None, ge=0, le=2.5)
    input_early_s: float | None = Field(default=None, ge=.2, le=1.5)
    input_late_s: float | None = Field(default=None, ge=.06, le=.4)


class AgentReply(BaseModel):
    model_config = ConfigDict(extra='forbid')
    reply: str = Field(min_length=1, max_length=1500)
    plan: MapPlan | None = None
    operation: Literal['replace', 'edit', 'practice', 'explain'] = 'replace'
    target_skill_id: str | None = Field(default=None, pattern='^[a-z][a-z0-9_]{0,31}$')
    patch: SkillPatch | None = None
    repetitions: int = Field(default=3, ge=1, le=6)
    source_event_id: str | None = Field(default=None, pattern='^[0-9a-f]{32}$')


def apply_skill_operation(proposed, base_plan, target_skill_id=None):
    """Apply local changes ourselves so unrelated action parameters cannot drift."""
    if proposed.operation == 'replace':
        if proposed.plan is None:
            return None, []
        return proposed.plan.model_dump(exclude_none=True), []
    if proposed.operation == 'explain':
        return None, []
    if base_plan is None:
        raise ValueError('局部修改需要一份可定位的地图计划')
    plan = MapPlan.model_validate(base_plan).model_dump(exclude_none=True)
    skill_id = target_skill_id or proposed.target_skill_id
    if target_skill_id and proposed.target_skill_id and target_skill_id != proposed.target_skill_id:
        raise ValueError('修改目标与选中的失败动作不一致')
    target = next((s for s in plan['segments'] if s['id'] == skill_id), None)
    if target is None:
        raise ValueError('请使用当前计划或失败记录中的有效动作 ID')
    patch = proposed.patch.model_dump(exclude_none=True) if proposed.patch else {}
    if proposed.operation == 'edit' and not patch:
        raise ValueError('局部修改必须指定至少一个参数')
    changes = [{'skill_id': skill_id, 'field': key, 'before': target.get(key), 'after': value}
               for key, value in patch.items() if target.get(key) != value]
    target.update(patch)
    if proposed.operation == 'practice':
        plan['segments'] = [{**target, 'id': f'practice_{i + 1}'} for i in range(proposed.repetitions)]
    return MapPlan.model_validate(plan).model_dump(exclude_none=True), changes


def plans_dir():
    return path('PARKOUR_AGENT_PLAN_DIR', ROOT / 'parkour_demo/artifacts/agent/plans')


def check_plan_id(plan_id):
    if not isinstance(plan_id, str) or not re.fullmatch('[0-9a-f]{24}', plan_id):
        raise ValueError('地图计划标识无效')
    return plan_id


def save_plan(plan):
    data = MapPlan.model_validate(plan).model_dump(exclude_none=True)
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    plan_id = hashlib.sha256(raw).hexdigest()[:24]
    directory = plans_dir()
    directory.mkdir(parents=True, exist_ok=True)
    # Spawned generation processes must see either the complete plan or no plan.
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(raw)
    try:
        os.replace(temporary, directory / f'{plan_id}.json')
    finally:
        temporary.unlink(missing_ok=True)
    return plan_id


def load_plan(plan_id):
    check_plan_id(plan_id)
    try:
        raw = (plans_dir() / f'{plan_id}.json').read_bytes()
    except FileNotFoundError as exc:
        raise ValueError('地图计划不存在，请重新生成') from exc
    if hashlib.sha256(raw).hexdigest()[:24] != plan_id:
        raise ValueError('地图计划校验失败')
    return MapPlan.model_validate_json(raw).model_dump(exclude_none=True)


def compile_episode(seed, index, plan):
    # courses installs the configured native package on sys.path before calling us.
    from pk.episode import body_for_run, episode_seed, to_json
    from pk.world import build_course
    from pk.motion import simulate
    from pk.dynamics import resolve
    from pk.rig import Skeleton

    plan = MapPlan.model_validate(plan).model_dump(exclude_none=True)
    body = body_for_run(seed)
    course = build_course(episode_seed(seed, index), plan['style'], plan=plan)
    validate_geometry(course)
    state = simulate(course, Skeleton.load(body['model']), body['scale'], 48, 3)
    dyn, score, records = resolve(course, state, 48, episode_seed(seed, index))
    state.update(dyn=dyn, score=score, records=records)
    for key in ('cam', 'feet', 'joints', 'rot'):
        if not np.isfinite(state[key]).all():
            raise ValueError(f'生成的 {key} 轨迹含非有限值')
    if np.max(np.linalg.norm(np.diff(state['feet'], axis=0), axis=1)) > 100:
        raise ValueError('角色轨迹不连续')
    result = to_json(index, seed, body, course, state)
    claimed = set()
    for segment, native in zip(result['segments'], course.segs):
        index_in_plan = getattr(native, 'plan_index', None)
        if index_in_plan is None:
            continue
        specification = plan['segments'][index_in_plan]
        expected = 'turn' if specification['action'].startswith('turn_') else specification['action']
        primary = specification['id'] not in claimed and segment['label'] == expected
        segment.update(skill_id=specification['id'], plan_index=index_in_plan, is_skill=primary,
                       skill_action=specification['action'], input_early_s=specification['input_early_s'],
                       input_late_s=specification['input_late_s'])
        if primary:
            claimed.add(specification['id'])
    if len(claimed) != len(plan['segments']):
        raise ValueError('计划中的动作未全部生成')
    result['info']['skills'] = [dict(id=s['skill_id'], action=s['skill_action'], segment_index=i,
                                   ordinal=s['plan_index'] + 1, t0=s['t0'], duration_s=s['dur'],
                                   input_early_s=s['input_early_s'], input_late_s=s['input_late_s'])
                               for i, s in enumerate(result['segments']) if s.get('is_skill')]
    counts = {}
    for skill in result['info']['skills']:
        counts[skill['action']] = counts.get(skill['action'], 0) + 1
        skill['action_ordinal'] = counts[skill['action']]
    result['info']['validation'] = {
        'schema': True, 'supported_endpoints': True, 'finite_motion': True,
        'continuous_feet': True, 'physics_simulation': False,
    }
    return result


def annotate_native_skills(episode):
    allowed = {'run', 'gap_jump', 'long_jump', 'vault', 'slide', 'climb', 'wall_run', 'balance', 'turn'}
    skills, counts = [], {}
    for index, segment in enumerate(episode['segments']):
        if segment['label'] not in allowed:
            continue
        action = segment['label']
        if action == 'turn':
            action = 'turn_right' if segment['yaw1'] > segment['yaw0'] else 'turn_left'
        counts[action] = counts.get(action, 0) + 1
        segment.update(skill_id=f'motion_{index}', skill_action=action, is_skill=True,
                       input_early_s=.85, input_late_s=.12)
        skills.append(dict(id=segment['skill_id'], action=action, segment_index=index,
                           ordinal=len(skills) + 1, action_ordinal=counts[action],
                           t0=segment['t0'], duration_s=segment['dur'], input_early_s=.85, input_late_s=.12))
    episode['info']['skills'] = skills
    return episode


def validate_geometry(course):
    """Check static run endpoints, primitive dimensions and timeline continuity.

    This checks the native kinematic trajectory; it is not a physics certificate.
    """
    if not 0 < course.duration <= 180 or len(course.prims) > 100000:
        raise ValueError('关卡过长或几何数量超出限制')
    for primitive in course.prims:
        if not np.isfinite(np.asarray(primitive[1:4], dtype=float)).all() or min(primitive[2]) <= 0:
            raise ValueError('建筑几何无效')
    for previous, current in zip(course.segs, course.segs[1:]):
        if math.dist(previous.p1, current.p0) > .1 or abs(previous.t0 + previous.dur - current.t0) > 1e-6:
            raise ValueError('动作段未连续连接')
    for segment in course.segs:
        if segment.move not in ('run', 'idle', 'turn', 'land'):
            continue
        for point in (segment.p0, segment.p1):
            def supported(piece):
                direction = complex(math.cos(math.radians(piece.yaw)), math.sin(math.radians(piece.yaw)))
                local = (complex(*point[:2]) - piece.a) / direction
                length = abs(piece.b - piece.a)
                return (abs(point[2] - piece.z) < 2 and
                        -piece.ext_a - 5 <= local.real <= length + piece.ext_b + 5 and
                        abs(local.imag) <= piece.half + 5)
            if not any(supported(piece) for piece in course.pieces):
                raise ValueError('奔跑或落地端点缺少屋顶支撑')
