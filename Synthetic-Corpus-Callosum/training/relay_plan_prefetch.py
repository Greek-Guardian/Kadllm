"""Compute the existing exact alignment on CPU ahead of the GPU microbatch."""

from common_endpoints import Alignment


def initialize_worker(a, b):
    from transformers import AutoTokenizer

    global alignment
    alignment = Alignment(*(AutoTokenizer.from_pretrained(p) for p in (a, b)))


def plan_batch(rows):
    return [alignment.plan(row.tolist()) for row in rows]
