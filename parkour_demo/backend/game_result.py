"""Validate the client simulation's end-of-round statistics before saving them."""
import math


def game_result(value):
    # Older stream clients may finish without game statistics.
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError('游戏结果无效')
    result = {}
    for key, maximum in [('coins', 10**9), ('coin_goal', 100000), ('score', 10**12)]:
        item = value.get(key)
        if type(item) is not int or not (1 if key == 'coin_goal' else 0) <= item <= maximum:
            raise ValueError('金币或得分统计无效')
        result[key] = item
    for key in ('distance', 'elapsed_seconds'):
        item = value.get(key)
        if type(item) not in (int, float) or not math.isfinite(item) or not 0 <= item <= 10**12:
            raise ValueError('距离或时间统计无效')
        result[key] = item
    outcome = value.get('outcome')
    if outcome not in ('won', 'stopped') or outcome == 'won' and result['coins'] < result['coin_goal']:
        raise ValueError('游戏胜利结果无效')
    result['outcome'] = outcome
    return result
