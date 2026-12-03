"""Per-session access to the paper's reference and optimized memory adapters."""
import os
from unboundrun.geometry import validate_geometry

MEMORY_POLICIES = ('fifo19', 'reference', 'fast', 'cached')


def policy_name(value=None):
    value = value or os.getenv('PARKOUR_MEMORY','reference')
    if value not in MEMORY_POLICIES:
        raise ValueError(f'Unknown memory policy {value!r}; choose {MEMORY_POLICIES}')
    return value


def detach_memory(engine):
    memory = getattr(engine, '_unboundrun_memory', None)
    if memory is not None:
        memory.detach()
        engine._unboundrun_memory = None


def prepare_session(engine):
    """Drop graphs holding the previous session's KV/reference tensor pointers."""
    detach_memory(engine)
    for name in ('graph_cache','graph_banks'):
        cache = getattr(engine,name,None)
        if cache is not None:
            cache.clear()
    if hasattr(engine,'graph_state'):
        engine.graph_state = None


def attach_memory(engine, policy=None, *, capacity=None, verify_graph=False):
    """Call immediately after engine.start(), before denoising or graph warmup."""
    policy = policy_name(policy)
    if policy == 'fifo19':
        engine._unboundrun_memory = None
        return None
    if policy in ('fast','cached') and tuple(engine.size)!=(832,480):
        raise ValueError('Optimized memory requires the native 832x480 profile; use reference at other sizes')
    if policy in ('fast','cached'):
        capacity = int(os.getenv('PARKOUR_MEMORY_GPU_SLOTS','32')) if capacity is None else capacity
        if not isinstance(capacity,int) or capacity < 20:
            raise ValueError('PARKOUR_MEMORY_GPU_SLOTS must be an integer >=20 (sink plus active history)')
    if policy=='reference':
        from parkour_demo.backend.visibility_memory import VisibilityMemory
        memory = VisibilityMemory(engine,verify_graph=verify_graph)
    elif policy=='fast':
        from parkour_demo.backend.fast_memory import FastVisibilityMemory
        memory = FastVisibilityMemory(engine,capacity=capacity,verify_graph=verify_graph)
    else:
        from parkour_demo.backend.packed_memory import PackedVisibilityMemory
        memory = PackedVisibilityMemory(engine,capacity=capacity,verify_graph=verify_graph,backend='dense')
    engine._unboundrun_memory = memory
    return memory


def set_geometry(engine, geometry):
    memory = getattr(engine,'_unboundrun_memory',None)
    if memory is not None:
        if geometry is None:
            raise ValueError('Visibility memory requires current engine geometry; image-only streams can use fifo19')
        memory.current_geometry = validate_geometry(geometry)


def memory_metrics(engine):
    memory = getattr(engine,'_unboundrun_memory',None)
    return dict(getattr(memory,'last_metrics',{})) if memory is not None else {}


def close_session(engine):
    detach_memory(engine)
    engine.close()


def push(engine, frames, geometry=None):
    set_geometry(engine,geometry)
    result,timing = engine.push(frames)
    timing.update(memory_metrics(engine))
    return result,timing


def model_step(engine, condition, geometry=None):
    set_geometry(engine,geometry)
    return engine.model_step(condition)
