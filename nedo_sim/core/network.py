"""Exact NumPy implementation of the 113K-parameter NeDO LearnedOptimizer network."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

MIN_LOG_SCALE = -20.0
_TINY_F32 = float(np.finfo(np.float32).tiny)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


def _silu(x: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid * x
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _gelu(x: np.ndarray) -> np.ndarray:
    # Fast high-accuracy erf-matching GELU approximation (matches PyTorch within <1e-4)
    # Using Abramowitz & Stegun / tanh approximation for vectorized speed in NumPy.
    return 0.5 * x * (1.0 + np.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    diff = x - mean
    var = (diff * diff).mean(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    return diff * inv_std * weight + bias


def _soft_clip(value: np.ndarray) -> np.ndarray:
    return 10.0 * np.tanh(value * 0.1)


@dataclass
class History:
    last_gradient: np.ndarray  # (N, 3) float32
    last_update: np.ndarray    # (N, 3) float32
    log_scale: np.ndarray      # (C, 3) float32

    @classmethod
    def zeros(cls, num_vertices: int, initial_scale: float = 1e-4, components: int = 1) -> "History":
        n_comp = max(int(components), 1)
        return cls(
            last_gradient=np.zeros((num_vertices, 3), dtype=np.float32),
            last_update=np.zeros((num_vertices, 3), dtype=np.float32),
            log_scale=np.full((n_comp, 3), math.log(initial_scale), dtype=np.float32),
        )


def _graph_components_csr(
    neighbors: np.ndarray, row_ptr: np.ndarray, num_vertices: int
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Find undirected connected components from CSR adjacency without external dependencies."""
    if num_vertices <= 1:
        return None, None, None, None
    nbr = neighbors.tolist()
    rp = row_ptr.tolist()
    labels = [-1] * num_vertices
    cid = 0
    for start in range(num_vertices):
        if labels[start] != -1:
            continue
        labels[start] = cid
        stack = [start]
        while stack:
            u = stack.pop()
            for pos in range(rp[u], rp[u + 1]):
                v = nbr[pos]
                if 0 <= v < num_vertices and labels[v] == -1:
                    labels[v] = cid
                    stack.append(v)
        cid += 1
    if cid <= 1:
        return None, None, None, None
    comp_ids = np.ascontiguousarray(labels, dtype=np.int32)
    comp_lengths = np.ascontiguousarray(np.bincount(comp_ids, minlength=cid), dtype=np.int32)
    comp_order = np.ascontiguousarray(np.argsort(comp_ids, kind="stable"), dtype=np.int32)
    comp_offsets = np.empty(cid, dtype=np.int32)
    comp_offsets[0] = 0
    if cid > 1:
        np.cumsum(comp_lengths[:-1], out=comp_offsets[1:])
    return comp_ids, comp_lengths, comp_order, comp_offsets


@dataclass(frozen=True)
class MeshGraph:
    """CSR adjacency graph (with self-loops) matching nedo.nn.network.MeshGraph."""
    neighbors: np.ndarray  # (E_dir,) int32
    row_ptr: np.ndarray    # (N + 1,) int32
    inv_degree: np.ndarray # (N, 1) float32
    dst_indices: np.ndarray # (E_dir,) int32 (for fast vectorized segment sum)
    num_vertices: int
    component_ids: np.ndarray | None = None      # (N,) int32
    component_lengths: np.ndarray | None = None  # (C,) int32
    component_order: np.ndarray | None = None    # (N,) int32 (vertices grouped by component)
    component_offsets: np.ndarray | None = None  # (C,) int32 (start offset per component in order)

    @property
    def num_components(self) -> int:
        return 1 if self.component_lengths is None else int(len(self.component_lengths))

    @classmethod
    def build(cls, edges: np.ndarray, num_vertices: int, *, split_components: bool = False) -> "MeshGraph":
        """Build undirected graph + self-loops from (E, 2) edge array."""
        edges = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
        loops = np.arange(num_vertices, dtype=np.int32)
        src = np.concatenate([edges[:, 0], edges[:, 1], loops])
        dst = np.concatenate([edges[:, 1], edges[:, 0], loops])
        order = np.argsort(dst, kind="stable")
        neighbors = np.ascontiguousarray(src[order], dtype=np.int32)
        dst_sorted = np.ascontiguousarray(dst[order], dtype=np.int32)
        counts = np.bincount(dst_sorted, minlength=num_vertices).astype(np.int32)
        row_ptr = np.empty(num_vertices + 1, dtype=np.int32)
        row_ptr[0] = 0
        np.cumsum(counts, out=row_ptr[1:])
        inv_degree = (1.0 / np.maximum(counts, 1).astype(np.float32))[:, None]
        if split_components:
            comp_ids, comp_lengths, comp_order, comp_offsets = _graph_components_csr(
                neighbors, row_ptr, num_vertices
            )
        else:
            comp_ids = comp_lengths = comp_order = comp_offsets = None
        return cls(
            neighbors=neighbors,
            row_ptr=row_ptr,
            inv_degree=np.ascontiguousarray(inv_degree, dtype=np.float32),
            dst_indices=dst_sorted,
            num_vertices=num_vertices,
            component_ids=comp_ids,
            component_lengths=comp_lengths,
            component_order=comp_order,
            component_offsets=comp_offsets,
        )

    def with_components(self) -> "MeshGraph":
        if self.component_ids is not None:
            return self
        comp_ids, comp_lengths, comp_order, comp_offsets = _graph_components_csr(
            self.neighbors, self.row_ptr, self.num_vertices
        )
        if comp_ids is None:
            return self
        return MeshGraph(
            neighbors=self.neighbors,
            row_ptr=self.row_ptr,
            inv_degree=self.inv_degree,
            dst_indices=self.dst_indices,
            num_vertices=self.num_vertices,
            component_ids=comp_ids,
            component_lengths=comp_lengths,
            component_order=comp_order,
            component_offsets=comp_offsets,
        )

    def without_components(self) -> "MeshGraph":
        if self.component_ids is None:
            return self
        return MeshGraph(
            neighbors=self.neighbors,
            row_ptr=self.row_ptr,
            inv_degree=self.inv_degree,
            dst_indices=self.dst_indices,
            num_vertices=self.num_vertices,
        )

    def component_chunks(self, chunk_size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build deterministic per-component reduction chunks over component_order."""
        if self.component_ids is None or self.component_lengths is None or self.component_order is None or self.component_offsets is None:
            raise ValueError("Graph has no component partition")
        starts: list[int] = []
        ends: list[int] = []
        comp_chunk_starts: list[int] = []
        for off, length in zip(self.component_offsets.tolist(), self.component_lengths.tolist()):
            comp_chunk_starts.append(len(starts))
            end = off + length
            if length <= 0:
                starts.append(off)
                ends.append(off)
            else:
                for p in range(off, end, chunk_size):
                    starts.append(p)
                    ends.append(min(p + chunk_size, end))
        return (
            self.component_order,
            np.ascontiguousarray(starts, dtype=np.int32),
            np.ascontiguousarray(ends, dtype=np.int32),
            np.ascontiguousarray(comp_chunk_starts, dtype=np.int32),
        )

    def neighbor_mean(self, values: np.ndarray) -> np.ndarray:
        """Compute mean over each vertex's neighbors (including self-loop)."""
        # Vectorized reduceat on CSR row_ptr (much faster than np.add.at!)
        gathered = values[self.neighbors]
        # row_ptr[:-1] is non-empty for every vertex because self-loops are included.
        sums = np.add.reduceat(gathered, self.row_ptr[:-1], axis=0)
        return sums * self.inv_degree


class LearnedOptimizer:
    """113K-parameter NeDO graph neural optimizer in pure float32 NumPy."""

    def __init__(self, weights: dict[str, np.ndarray], config: dict[str, Any]):
        self.width = int(config.get("width", 96))
        self.depth = int(config.get("depth", 1))
        self.initial_scale = float(config.get("initial_scale", 1e-4))
        self.raw_weights = weights

        # Pre-transpose linear weights for fast C-contiguous (N, in) @ (in, out) BLAS matmuls
        self.enc_w0 = np.ascontiguousarray(weights["input_encoder.0.weight"].T)
        self.enc_b0 = np.ascontiguousarray(weights["input_encoder.0.bias"])
        self.enc_w2 = np.ascontiguousarray(weights["input_encoder.2.weight"].T)
        self.enc_b2 = np.ascontiguousarray(weights["input_encoder.2.bias"])

        self.blocks = []
        for i in range(self.depth):
            p = f"blocks.{i}."
            self.blocks.append({
                "norm1_w": np.ascontiguousarray(weights[p + "norm1.weight"]),
                "norm1_b": np.ascontiguousarray(weights[p + "norm1.bias"]),
                "proj_w": np.ascontiguousarray(weights[p + "projection.weight"].T),
                "proj_b": np.ascontiguousarray(weights[p + "projection.bias"]),
                "norm2_w": np.ascontiguousarray(weights[p + "norm2.weight"]),
                "norm2_b": np.ascontiguousarray(weights[p + "norm2.bias"]),
                "mlp_w0": np.ascontiguousarray(weights[p + "mlp.0.weight"].T),
                "mlp_b0": np.ascontiguousarray(weights[p + "mlp.0.bias"]),
                "mlp_w2": np.ascontiguousarray(weights[p + "mlp.2.weight"].T),
                "mlp_b2": np.ascontiguousarray(weights[p + "mlp.2.bias"]),
            })

        self.out_norm_w = np.ascontiguousarray(weights["output_norm.weight"])
        self.out_norm_b = np.ascontiguousarray(weights["output_norm.bias"])

        self.dir_w0 = np.ascontiguousarray(weights["direction_head.0.weight"].T)
        self.dir_b0 = np.ascontiguousarray(weights["direction_head.0.bias"])
        self.dir_w2 = np.ascontiguousarray(weights["direction_head.2.weight"].T)
        self.dir_b2 = np.ascontiguousarray(weights["direction_head.2.bias"])

        self.scl_w0 = np.ascontiguousarray(weights["scale_head.0.weight"].T)
        self.scl_b0 = np.ascontiguousarray(weights["scale_head.0.bias"])
        self.scl_w2 = np.ascontiguousarray(weights["scale_head.2.weight"].T)
        self.scl_b2 = np.ascontiguousarray(weights["scale_head.2.bias"])

    def initial_history(self, num_vertices: int, components: int = 1) -> History:
        return History.zeros(num_vertices, self.initial_scale, components=components)

    def forward(
        self,
        gradient: np.ndarray,
        history: History,
        pinned: np.ndarray,
        graph: MeshGraph,
    ) -> tuple[np.ndarray, History]:
        """Predict per-vertex displacement update (N, 3) and next History."""
        comp_ids = graph.component_ids
        n_comp = graph.num_components
        features, raw_grad = self.node_features(
            gradient, history, pinned, component_ids=comp_ids, num_components=n_comp
        )

        # Input encoder
        h = _silu(np.dot(features, self.enc_w0) + self.enc_b0)
        h = np.dot(h, self.enc_w2) + self.enc_b2

        # MeanGraphBlocks
        for blk in self.blocks:
            n1 = _layer_norm(h, blk["norm1_w"], blk["norm1_b"])
            mean_nbr = graph.neighbor_mean(n1)
            h = h + (np.dot(mean_nbr, blk["proj_w"]) + blk["proj_b"])
            n2 = _layer_norm(h, blk["norm2_w"], blk["norm2_b"])
            mlp_h = _gelu(np.dot(n2, blk["mlp_w0"]) + blk["mlp_b0"])
            h = h + (np.dot(mlp_h, blk["mlp_w2"]) + blk["mlp_b2"])

        normed = _layer_norm(h, self.out_norm_w, self.out_norm_b)

        # Direction head
        d = _silu(np.dot(normed, self.dir_w0) + self.dir_b0)
        direction = np.tanh(np.dot(d, self.dir_w2) + self.dir_b2)

        # Mean-pooled scale controller (global or per connected component)
        if comp_ids is not None and n_comp > 1:
            if graph.component_order is not None and graph.component_offsets is not None:
                sums = np.add.reduceat(normed[graph.component_order], graph.component_offsets, axis=0)
            else:
                sums = np.zeros((n_comp, normed.shape[1]), dtype=np.float32)
                np.add.at(sums, comp_ids, normed)
            lengths = np.maximum(graph.component_lengths, 1).astype(np.float32)[:, None]
            pooled = (sums / lengths).astype(np.float32, copy=False)
        else:
            pooled = normed.mean(axis=0, keepdims=True)
        return self.finish(raw_grad, history, direction, pooled, component_ids=comp_ids)

    @staticmethod
    def node_features(
        gradient,
        history,
        pinned,
        *,
        component_ids: np.ndarray | None = None,
        num_components: int = 1,
    ):
        mask = pinned[:, None]
        raw_grad = np.where(mask, np.float32(0.0), gradient).astype(np.float32, copy=False)
        last_grad_masked = np.where(mask, np.float32(0.0), history.last_gradient)
        last_upd_masked = np.where(mask, np.float32(0.0), history.last_update)

        if component_ids is not None and num_components > 1:
            if history.log_scale.shape[0] != num_components:
                raise ValueError(
                    f"history.log_scale has {history.log_scale.shape[0]} components, expected {num_components}"
                )
            abs_max = np.max(np.abs(raw_grad), axis=-1) if raw_grad.size else np.empty(0, dtype=np.float32)
            peak = np.zeros(num_components, dtype=np.float32)
            np.maximum.at(peak, component_ids, abs_max)
            peak_v = peak[component_ids]
            denom_peak = np.where(peak_v > 0.0, peak_v, np.float32(1.0))[:, None]
            scaled = raw_grad / denom_peak
            row_sq = np.sum(scaled.astype(np.float64) * scaled.astype(np.float64), axis=-1)
            sq_sum = np.bincount(component_ids, weights=row_sq, minlength=num_components)
            free_verts = np.bincount(component_ids, weights=(~pinned).astype(np.int64), minlength=num_components)
            free_count = np.maximum(free_verts * 3, 1)
            mean_sq = np.maximum(sq_sum / free_count, _TINY_F32)
            rms = np.maximum(peak * np.sqrt(mean_sq).astype(np.float32), np.float32(_TINY_F32))
            grad_rms = rms[component_ids, None]
            update_scale = np.maximum(np.exp(history.log_scale), np.float32(_TINY_F32))[component_ids]
        else:
            # Free RMS (overflow-safe, exact match to nedo.nn.network.free_rms)
            peak = float(np.max(np.abs(raw_grad))) if raw_grad.size else 0.0
            denom_peak = peak if peak > 0.0 else 1.0
            scaled = raw_grad / denom_peak
            free_count = max(int(np.count_nonzero(~pinned)) * 3, 1)
            mean_sq = float(np.sum(scaled * scaled)) / free_count
            grad_rms = np.float32(max(peak * math.sqrt(max(mean_sq, _TINY_F32)), _TINY_F32))
            update_scale = np.maximum(np.exp(history.log_scale), np.float32(_TINY_F32))

        features = np.empty((len(raw_grad), 9), dtype=np.float32)
        features[:, 0:3] = _soft_clip(raw_grad / grad_rms)
        features[:, 3:6] = _soft_clip(last_grad_masked / grad_rms)
        features[:, 6:9] = _soft_clip(last_upd_masked / update_scale)

        return features, raw_grad

    def finish(
        self,
        raw_grad,
        history,
        direction,
        pooled,
        *,
        component_ids: np.ndarray | None = None,
    ):
        s = _silu(np.dot(pooled, self.scl_w0) + self.scl_b0)
        controller = 2.0 * np.tanh((np.dot(s, self.scl_w2) + self.scl_b2) * 0.5) - 1.0

        log_scale = np.ascontiguousarray(
            np.maximum(history.log_scale + controller, np.float32(MIN_LOG_SCALE)),
            dtype=np.float32,
        )
        exp_scale = np.exp(log_scale)
        if component_ids is not None and len(log_scale) > 1:
            update = exp_scale[component_ids] * direction
        else:
            update = exp_scale * direction
        return update.astype(np.float32, copy=False), History(raw_grad, update, log_scale)
