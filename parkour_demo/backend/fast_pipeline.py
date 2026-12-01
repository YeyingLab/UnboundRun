"""Keep DiT work separate from condition-transfer waits in the encoder thread."""
import time

import torch

from parkour_demo.backend.engine import PipelineEngine


class FastMemoryPipelineEngine(PipelineEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_stream = torch.cuda.Stream(device=self.device)
        self.memory_stream_synchronization = True

    def start(self, *args, **kwargs):
        result = super().start(*args, **kwargs)
        self.model_stream.wait_stream(torch.cuda.current_stream(self.device))
        return result

    @torch.inference_mode()
    def encode_step(self, frames):
        condition, elapsed = super().encode_step(frames)
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.device))
        condition._parkour_condition_ready = ready
        return condition, elapsed

    @torch.inference_mode()
    def model_step(self, condition):
        torch.cuda.set_device(self.device)
        start = time.perf_counter()
        with torch.cuda.stream(self.model_stream):
            self.model_stream.wait_event(condition._parkour_condition_ready)
            latent = self.denoise(condition)
            result = latent.to(self.decode_device)
            self.model_stream.synchronize()
        index = self.index
        self.index += 1
        return result, (time.perf_counter() - start) * 1000, index
