"""Frozen dense decoders, shared KL supervision and bounded-memory head gradients."""

from math import isfinite
import os
from statistics import median
import time

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .architectures import core as _core, segment as _segment, output_head


def enable_strict():
    """Call before creating CUDA tensors. Refuse operations without deterministic kernels."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False


def _tile(head, h, teacher, chunk, gain, total):
    """One head projection group, preserving the order of KL reductions."""
    pred = head(h)
    gold = head(teacher)
    dlogits = torch.empty_like(pred)
    for j in range(0, len(h), chunk):
        part = slice(j, j + chunk)
        logits = pred[part].detach().requires_grad_()
        loss = (
            F.kl_div(
                logits.float().log_softmax(-1),
                gold[part].float().log_softmax(-1),
                log_target=True,
                reduction="none",
            )
            .sum(-1)
            .sum()
        )
        total += loss.detach()
        dlogits[part] = torch.autograd.grad(loss * gain, logits)[0]
    return torch.autograd.grad(pred, h, dlogits)[0]


class _HeadGraph:
    """Static buffers only. No optimizer or trainable parameter enters capture."""

    def __init__(self, head, chunk, rows):
        device = head.weight.device
        with torch.cuda.device(device):
            self.h = head.weight.new_zeros((rows, head.in_features), requires_grad=True)
            self.teacher = torch.zeros_like(self.h)
            self.total = torch.zeros((), dtype=torch.float32, device=device)
            self.gain = torch.ones_like(self.total)
            args = (head, self.h, self.teacher, chunk, self.gain, self.total)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _tile(*args)
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.grad = _tile(*args)
        self.failed = False

    @torch.no_grad()
    def replay(self, h, teacher, gain, total):
        with torch.cuda.device(self.h.device):
            self.h.copy_(h)
            self.teacher.copy_(teacher)
            self.gain.fill_(gain)
            self.total.copy_(total)
            self.graph.replay()
            total.copy_(self.total)
            return self.grad


def _chunked_backward(head, student, teacher, chunk, projection, scale, graph=None):
    """Compute dKL/dstudent in slices, then backprop through the reader once."""
    flat = student.detach().flatten(0, 1)
    target = teacher.flatten(0, 1)
    grad = torch.empty_like(flat)
    total = flat.new_zeros((), dtype=torch.float32)
    n = len(flat)
    for offset in range(0, n, projection):
        stop = min(offset + projection, n)
        h, gold = flat[offset:stop], target[offset:stop]
        if graph is not None and not graph.failed and len(h) == projection:
            try:
                result = graph.replay(h, gold, scale / n, total)
            except RuntimeError:
                # The graph never accumulates into bridge gradients. Retry only
                # this tile and permanently bypass this graph on subsequent calls.
                graph.failed = True
            else:
                grad[offset:stop].copy_(result)
                continue
        grad[offset:stop] = _tile(
            head, h.requires_grad_(), gold, chunk, scale / n, total
        )
    student.backward(grad.reshape_as(student))
    return total / n


class FrozenPair:
    """Cuts count completed blocks. Each batch contains aligned, unpadded sequences."""

    def __init__(
        self, donor, reader, donor_cut, reader_cut, *, checkpoint_suffix=False
    ):
        a, b = _core(donor, donor_cut), _core(reader, reader_cut)
        donor.requires_grad_(False).eval()
        reader.requires_grad_(False).eval()
        self.prefix = _segment(a, 0, donor_cut)
        self.suffix = _segment(b, reader_cut, None)
        self.teacher = b
        self.head = output_head(reader)
        self.checkpoint_suffix = checkpoint_suffix
        self.donor_device = a.embed_tokens.weight.device
        self.reader_device = b.embed_tokens.weight.device
        self._tuned = {}
        self._graphs = {}

    def to(self, device, donor_device=None):
        """Place only the active prefix, text teacher and head on accelerators."""
        destination = torch.device(device)
        source = torch.device(donor_device or device)
        if (
            source != destination
            and self.prefix.embed_tokens is self.teacher.embed_tokens
        ):
            raise ValueError("A shared backbone must stay on the same device")
        self._graphs.clear()
        self._tuned.clear()
        self.prefix.to(source)
        self.teacher.to(destination)
        self.suffix.to(destination)
        self.head.to(destination)
        self.donor_device = self.prefix.embed_tokens.weight.device
        self.reader_device = self.head.weight.device
        return self

    @torch.no_grad()
    def _prepare(self, donor_ids, reader_ids, ends):
        if any(
            t.ndim != 2 or t.dtype != torch.long or not t.numel()
            for t in (donor_ids, reader_ids, ends)
        ):
            raise ValueError("Use nonempty [batch, sequence] LongTensors")
        if reader_ids.shape != ends.shape or len(donor_ids) != len(reader_ids):
            raise ValueError("Each reader token needs one donor endpoint")
        if (
            (ends[:, 0] < 0)
            | (ends[:, -1] >= donor_ids.size(1))
            | (ends[:, 1:] <= ends[:, :-1]).any(dim=1)
        ).any():
            raise ValueError("Donor endpoints must increase strictly and be in range")

        # On separate GPUs both independent forwards can run before the transfer.
        a = donor_ids.to(self.donor_device, non_blocking=True)
        b = reader_ids.to(self.reader_device, non_blocking=True)
        indices = ends.to(self.donor_device, non_blocking=True)
        x = self.prefix(
            input_ids=a, use_cache=False, return_dict=True
        ).last_hidden_state
        target = self.teacher(
            input_ids=b, use_cache=False, return_dict=True
        ).last_hidden_state
        aligned = x.gather(1, indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        return aligned.to(self.reader_device, non_blocking=True).float(), target

    def _read(self, mapped):
        return self.suffix(
            inputs_embeds=mapped, use_cache=False, return_dict=True
        ).last_hidden_state

    def _run(
        self,
        donor_ids,
        reader_ids,
        ends,
        bridges,
        chunk_size,
        scale,
        projection,
        graph=None,
        positions=None,
    ):
        if not bridges or chunk_size < 1 or not isfinite(scale):
            raise ValueError(
                "Expected bridges, positive chunk size and finite loss scale"
            )
        if any(
            p.dtype != torch.float32 or p.device != self.reader_device
            for bridge in bridges
            for p in bridge.parameters()
        ):
            raise ValueError("Bridge parameters must be FP32 on the reader device")
        if isinstance(positions, tuple):
            if (
                not positions
                or any(type(i) is not int for i in positions)
                or tuple(sorted(set(positions))) != positions
                or not 0 <= positions[0] <= positions[-1] < reader_ids.size(1)
            ):
                raise ValueError("Invalid supervised indices")
            selected = positions
        elif positions is not None and not 0 < positions <= reader_ids.size(1):
            raise ValueError("Invalid KL prefix length")
        else:
            selected = slice(None, positions)
        aligned, target = self._prepare(donor_ids, reader_ids, ends)
        losses = []
        for bridge in bridges:
            mapped = bridge(aligned).to(target.dtype)
            if mapped.shape != target.shape:
                raise ValueError(
                    "Bridge output does not match the reader hidden states"
                )
            if self.checkpoint_suffix:
                student = checkpoint(self._read, mapped, use_reentrant=False)
            else:
                student = self._read(mapped)
            losses.append(
                _chunked_backward(
                    self.head,
                    student[:, selected, :],
                    target[:, selected, :],
                    chunk_size,
                    projection,
                    scale,
                    graph,
                )
            )
            del mapped, student
        values = torch.stack(losses).tolist()
        if not all(map(isfinite, values)):
            raise FloatingPointError("Non-finite KL: discard accumulated gradients")
        return values

    @staticmethod
    def _key(a, b, bridges, chunk, positions=None):
        return a.shape, b.shape, tuple(id(m) for m in bridges), chunk, positions

    def backward(
        self,
        donor_ids,
        reader_ids,
        ends,
        bridges,
        chunk_size,
        scale=1.0,
        positions=None,
    ):
        """Accumulate scaled gradients and return unscaled mean KL per bridge."""
        key = self._key(donor_ids, reader_ids, bridges, chunk_size, positions)
        return self._run(
            donor_ids,
            reader_ids,
            ends,
            bridges,
            chunk_size,
            scale,
            self._tuned.get(key, chunk_size),
            self._graphs.get(key),
            positions,
        )

    def autotune(
        self,
        donor_ids,
        reader_ids,
        ends,
        bridges,
        chunk_size,
        candidates=(64, 128),
        scale=1.0,
        cuda_graph=False,
        positions=None,
    ):
        """Time real backward passes without optimizer steps; preserve incoming gradients."""
        if not torch.are_deterministic_algorithms_enabled():
            raise RuntimeError("Call enable_strict() before initializing the models")
        if chunk_size < 1 or not scale:
            raise ValueError("Expected positive chunk size and nonzero scale")
        params = [p for m in bridges for p in m.parameters() if p.requires_grad]
        saved = [p.grad for p in params]
        key = self._key(donor_ids, reader_ids, bridges, chunk_size, positions)
        self._tuned.pop(key, None)
        self._graphs.pop(key, None)
        devices = {
            d for d in (self.donor_device, self.reader_device) if d.type == "cuda"
        }

        def sync():
            for device in devices:
                torch.cuda.synchronize(device)

        def trial(size, graph=None):
            for p in params:
                p.grad = None
            sync()
            begin = time.perf_counter()
            loss = self._run(
                donor_ids,
                reader_ids,
                ends,
                bridges,
                chunk_size,
                scale,
                size,
                graph,
                positions,
            )
            sync()
            elapsed = time.perf_counter() - begin
            return loss, elapsed

        def measure(size, graph=None):
            samples = []
            for _ in range(3):
                values, duration = trial(size, graph)
                if (
                    (graph is not None and graph.failed)
                    or values != expected
                    or not all(
                        torch.equal(p.grad, g) for p, g in zip(params, reference)
                    )
                ):
                    return None
                samples.append(duration)
            return median(samples)

        graph_status = "disabled"
        graph_seconds = None
        timings = {}
        best = chunk_size
        try:
            expected, _ = trial(chunk_size)
            if not params or any(
                p.grad is None or not torch.isfinite(p.grad).all() for p in params
            ):
                raise FloatingPointError(
                    "Reference gradients must be present and finite"
                )
            reference = [p.grad.clone() for p in params]
            active_rows = reader_ids.numel()
            if positions is not None:
                n = len(positions) if isinstance(positions, tuple) else positions
                active_rows = reader_ids.size(0) * n
            for size in dict.fromkeys((chunk_size, *candidates)):
                if size != chunk_size and (
                    size < chunk_size or size % chunk_size or size > active_rows
                ):
                    continue
                try:
                    timings[size] = measure(size)
                except torch.cuda.OutOfMemoryError:
                    timings[size] = None
                if timings[size] is None:
                    if size == chunk_size:
                        raise RuntimeError(
                            "Reference replay failed, do not switch kernels"
                        )
                    continue
                if timings[size] < timings[best]:
                    best = size
            if cuda_graph:
                graph_status = "ineligible"
                if self.reader_device.type == "cuda" and active_rows >= best:
                    try:
                        graph = _HeadGraph(self.head, chunk_size, best)
                    except RuntimeError:
                        graph_status = "capture_failed"
                    else:
                        try:
                            graph_seconds = measure(best, graph)
                        except torch.cuda.OutOfMemoryError:
                            graph_status = "out_of_memory"
                        else:
                            if graph_seconds is None:
                                graph_status = (
                                    "replay_failed" if graph.failed else "mismatch"
                                )
                            elif graph_seconds >= timings[best]:
                                graph_status = "slower"
                            else:
                                self._graphs[key] = graph
                                graph_status = "enabled"
        finally:
            for p, grad in zip(params, saved):
                p.grad = grad
        self._tuned[key] = best
        return {
            "selected": best,
            "timings": timings,
            "graph_status": graph_status,
            "graph_seconds": graph_seconds,
        }
