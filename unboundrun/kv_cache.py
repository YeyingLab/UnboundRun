"""Fixed-size device KV cache with lossless CPU storage for older history."""
from collections import OrderedDict


class HistoryKVCache:
    """Map immutable logical frame IDs to reusable device slots.

    Only cache placement changes: every evicted frame remains available on the
    CPU. The backing device tensor never grows or moves, including at the old
    256/512-frame allocation boundaries.
    """
    def __init__(self, storage):
        if storage.ndim < 2 or storage.shape[1] < 1:
            raise ValueError('KV storage needs at least one frame slot')
        self.storage = storage
        self.capacity = storage.shape[1]
        self.resident = OrderedDict()
        self.archive = {}
        self.free = list(reversed(range(self.capacity)))

    def _allocate(self, protected=()):
        if self.free:
            return self.free.pop()
        protected = set(protected)
        victim = next((frame for frame in self.resident if frame not in protected), None)
        if victim is None:
            raise ValueError('GPU KV cache is smaller than the requested active history')
        slot = self.resident[victim]
        # Historical KV is immutable. Reuse an existing CPU copy on later
        # evictions rather than repeatedly transferring the same frame.
        if victim not in self.archive:
            self.archive[victim] = self.storage[:, slot].to('cpu', copy=True)
        del self.resident[victim]
        return slot

    def write(self, frame, writer):
        if frame in self.resident or frame in self.archive:
            raise ValueError(f'KV frame {frame} is already committed')
        slot = self._allocate()
        try:
            writer(slot)
        except BaseException:
            self.free.append(slot)
            raise
        self.resident[frame] = slot
        return slot

    def ensure(self, frames):
        frames = list(frames)
        if len(set(frames)) > self.capacity:
            raise ValueError('GPU KV cache is smaller than the requested active history')
        missing = set(frames) - self.resident.keys() - self.archive.keys()
        if missing:
            raise ValueError(f'Uncommitted KV frames: {sorted(missing)}')
        slots = []
        for frame in frames:
            if frame not in self.resident:
                slot = self._allocate(protected=frames)
                try:
                    self.storage[:, slot].copy_(self.archive[frame])
                except BaseException:
                    self.free.append(slot)
                    raise
                self.resident[frame] = slot
            self.resident.move_to_end(frame)
            slots.append(self.resident[frame])
        return slots

    @property
    def archived_bytes(self):
        return sum(value.numel() * value.element_size() for value in self.archive.values())

    def clear(self):
        self.resident.clear()
        self.archive.clear()
        self.free.clear()
        self.storage = None
