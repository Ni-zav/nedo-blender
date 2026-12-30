"""Per-mesh GPU inference. Physics and the three-channel scale controller stay on CPU."""
from __future__ import annotations

import sys

import numpy as np

from .native_bridge import NativeBackend


class MetalEncoder:
    name = "Metal"

    def __init__(self, net, graph, native):
        if native is None or not hasattr(native.lib, "metal_create"):
            raise RuntimeError("Install the macOS arm64 Metal wheel")
        if (net.width, net.depth) != (96, 1):
            raise ValueError("Metal requires width 96 and depth 1")
        self.lib = native.lib
        params = NativeBackend._network_weights(net)[:20]
        arrays = tuple(a[0] if isinstance(a, tuple) else a for a in params)
        n = graph.num_vertices
        self.num_components = graph.num_components
        if graph.component_ids is not None and self.num_components > 1:
            if not native.supports_component_scaling:
                raise RuntimeError("Update the macOS arm64 Metal wheel for per-component scaling")
            order, starts, ends, comp_chunk_starts = graph.component_chunks(128)
            self.context = self.lib.metal_create(
                n, arrays + (graph.neighbors, graph.row_ptr), order, starts, ends
            )
            self.sums = np.empty((len(starts), 96), dtype=np.float32)
            self.comp_chunk_starts = comp_chunk_starts
            self.comp_lengths = np.maximum(graph.component_lengths, 1).astype(np.float32)[:, None]
        else:
            self.context = self.lib.metal_create(n, arrays + (graph.neighbors, graph.row_ptr))
            self.sums = np.empty(((n + 127) // 128, 96), dtype=np.float32)
            self.comp_chunk_starts = None
            self.comp_lengths = None

    def encode(self, features):
        direction = np.empty((len(features), 3), dtype=np.float32)
        self.lib.metal_forward(self.context, features, direction, self.sums)
        if self.comp_chunk_starts is not None:
            pooled = np.add.reduceat(self.sums, self.comp_chunk_starts, axis=0) / self.comp_lengths
            return direction, pooled.astype(np.float32, copy=False)
        return direction, (self.sums.sum(axis=0, keepdims=True) / len(features)).astype(np.float32, copy=False)


class TorchEncoder:
    """Optional CUDA path. Keep model and CSR topology resident between iterations."""
    name = "CUDA"

    def __init__(self, net, graph, device="cuda"):
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("No CUDA device available to PyTorch")
        self.torch = torch
        self.device = device
        self.width = net.width
        self.depth = net.depth
        self.num_components = graph.num_components
        self.params = {k: torch.as_tensor(v, device=device) for k, v in net.raw_weights.items()}
        self.neighbors = torch.as_tensor(graph.neighbors, device=device)
        self.rows = torch.as_tensor(graph.row_ptr, device=device)
        if graph.component_ids is not None and self.num_components > 1:
            self.component_ids = torch.as_tensor(graph.component_ids, dtype=torch.long, device=device)
            self.component_lengths = torch.as_tensor(
                np.maximum(graph.component_lengths, 1).astype(np.float32)[:, None], device=device
            )
        else:
            self.component_ids = None
            self.component_lengths = None

    def encode(self, features):
        torch = self.torch
        fn = torch.nn.functional
        params = self.params

        def linear(x, key):
            return fn.linear(x, params[key + ".weight"], params[key + ".bias"])

        def norm(x, key):
            return fn.layer_norm(x, (self.width,), params[key + ".weight"], params[key + ".bias"])

        with torch.inference_mode():
            x = torch.as_tensor(features, device=self.device)
            h = linear(fn.silu(linear(x, "input_encoder.0")), "input_encoder.2")
            for i in range(self.depth):
                p = f"blocks.{i}."
                mean = fn.embedding_bag(self.neighbors, norm(h, p + "norm1"), self.rows,
                                        mode="mean", include_last_offset=True)
                h = h + linear(mean, p + "projection")
                mid = fn.gelu(linear(norm(h, p + "norm2"), p + "mlp.0"), approximate="tanh")
                h = h + linear(mid, p + "mlp.2")
            h = norm(h, "output_norm")
            direction = linear(fn.silu(linear(h, "direction_head.0")), "direction_head.2").tanh()
            if self.component_ids is not None and self.num_components > 1:
                pooled = h.new_zeros((self.num_components, self.width))
                pooled.index_add_(0, self.component_ids, h)
                pooled = pooled / self.component_lengths
            else:
                pooled = h.mean(dim=0, keepdim=True)
            return direction.cpu().numpy(), pooled.cpu().numpy()


def create_encoder(device, net, graph, native):
    if device == "AUTO":
        if graph.num_vertices < 8192 and native is not None:
            return None
        if sys.platform == "darwin":
            if (
                native is None
                or not hasattr(native.lib, "metal_create")
                or (net.width, net.depth) != (96, 1)
                or (graph.num_components > 1 and not native.supports_component_scaling)
            ):
                return None
            device = "METAL"
        else:
            from importlib.util import find_spec
            if find_spec("torch") is None:
                return None
            import torch
            if not torch.cuda.is_available():
                return None
            device = "CUDA"
    if device == "METAL":
        return MetalEncoder(net, graph, native)
    if device == "CUDA":
        return TorchEncoder(net, graph)
    return None
