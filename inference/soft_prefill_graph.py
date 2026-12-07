"""Replay the fixed-shape FLUX.2 video prefix on one CUDA stream per inference server."""
import torch
from torch.utils._pytree import tree_flatten, tree_unflatten


class PrefillGraph:
    """One immutable model per instance. The caller consumes each output before the next request."""

    def __init__(self, eager):
        self.eager = eager
        self.graph = None
        self.replays = 0
        self.eager_fallbacks = 0

    @staticmethod
    def signature(leaves):
        return tuple((v.shape, v.dtype, v.device, v.stride()) if isinstance(v, torch.Tensor)
                     else (type(v), v) for v in leaves)

    def __call__(self, **inputs):
        leaves, spec = tree_flatten(inputs)
        signature = self.signature(leaves)
        if self.graph is None:
            self.spec = spec
            self.input_signature = signature
            self.buffers = [v.detach().clone() if isinstance(v, torch.Tensor) else v for v in leaves]
            static_inputs = tree_unflatten(self.buffers, spec)
            capture_stream = torch.cuda.Stream()
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                self.eager(**static_inputs)
            torch.cuda.current_stream().wait_stream(capture_stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=capture_stream):
                self.output = self.eager(**static_inputs)
        elif self.spec != spec or self.input_signature != signature:
            self.eager_fallbacks += 1
            return self.eager(**inputs)
        else:
            for buf, value in zip(self.buffers, leaves):
                if isinstance(buf, torch.Tensor):
                    buf.copy_(value)
        self.graph.replay()
        self.replays += 1
        return self.output
