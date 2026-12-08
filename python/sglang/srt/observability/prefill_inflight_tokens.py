# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Lightweight calculation for the `sglang:num_prefill_inflight_tokens` gauge.

Computes total pending + active uncached prefill tokens across the scheduler
(waiting queue + PD prefill bootstrap queue + active chunked / launched /
running prefill requests, net of matched cached prefixes). Designed to be
called inside the scheduler's existing metrics update loop with zero hot-path
overhead.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, List, Optional, Tuple


def _req_seqlen(req: Any) -> int:
    seqlen = getattr(req, "seqlen", None)
    if seqlen is not None:
        return int(seqlen)
    origin = getattr(req, "origin_input_ids", None)
    output = getattr(req, "output_ids", None)
    return (len(origin) if origin is not None else 0) + (
        len(output) if output is not None else 0
    )


def _req_cached_prefix_len(req: Any) -> int:
    matched = int(getattr(req, "num_matched_prefix_tokens", 0) or 0)
    prefix_len = int(getattr(req, "prefix_len", 0) or 0)
    cached = max(matched, prefix_len)
    if cached == 0:
        prefix_indices = getattr(req, "prefix_indices", None)
        if prefix_indices is not None:
            cached = len(prefix_indices)
    return cached


def req_uncached_prefill_tokens(
    req: Any,
    storage_span: Optional[Tuple[int, int]] = None,
) -> int:
    """Return uncached prefill tokens remaining for a single request.

    Deducts matched prefix tokens (`max(num_matched_prefix_tokens, prefix_len)`)
    and, when provided, any confirmed external storage prefetch span
    `[start, end)` (matching `prefill_load_tokens` in `mem_cache/common.py`).
    """
    seqlen = _req_seqlen(req)
    cached = _req_cached_prefix_len(req)
    uncached = max(0, seqlen - cached)
    if storage_span is not None and uncached > 0:
        start, end = storage_span
        uncached -= max(0, min(end, seqlen) - max(start, cached))
    return max(0, uncached)


def _active_prefill_reqs_from_batch(batch: Any) -> List[Any]:
    """Extract requests currently undergoing prefill compute in `batch`.

    Excludes:
    - Decode-only batches (`DECODE`, or `convert_decode_to_extend` batches
      where `forward_mode` is `EXTEND` and `decoding_reqs` is populated).
    - Decoding rows in `MIXED` batches (`batch.decoding_reqs`).
    - Requests that have already finished or already generated output tokens
      (e.g., completed extend batches awaiting transition to decode).
    """
    if batch is None:
        return []
    reqs = getattr(batch, "reqs", None)
    if not reqs:
        return []

    forward_mode = getattr(batch, "forward_mode", None)
    decoding_reqs = getattr(batch, "decoding_reqs", None)

    if forward_mode is not None:
        is_mixed = bool(
            forward_mode.is_mixed() if hasattr(forward_mode, "is_mixed") else False
        )
        is_extend = bool(
            forward_mode.is_extend() if hasattr(forward_mode, "is_extend") else False
        )
        # convert_decode_to_extend (DP attention) leaves a decode batch in
        # EXTEND mode with decoding_reqs populated; it still only decodes.
        is_decode_viewed_as_extend = is_extend and not is_mixed and bool(decoding_reqs)
        if is_mixed:
            decode_ids = {id(r) for r in decoding_reqs or ()}
            candidates = [r for r in reqs if id(r) not in decode_ids]
        elif is_extend and not is_decode_viewed_as_extend:
            candidates = list(reqs)
        else:
            return []
    else:
        decode_ids = {id(r) for r in decoding_reqs or ()}
        candidates = [r for r in reqs if id(r) not in decode_ids]

    active: List[Any] = []
    for req in candidates:
        finished_fn = getattr(req, "finished", None)
        if callable(finished_fn) and finished_fn():
            continue
        # Once a non-chunked prefill finishes its forward pass, the first
        # sampled token is appended to output_ids before transitioning to
        # decode; skip such already-prefilled requests.
        output_ids = getattr(req, "output_ids", None)
        if output_ids is not None and len(output_ids) > 0:
            continue
        active.append(req)
    return active


def compute_prefill_inflight_tokens(
    *,
    waiting_queue: Iterable[Any] = (),
    running_batch: Any = None,
    chunked_reqs: Iterable[Any] = (),
    prefill_launched_reqs: Iterable[Any] = (),
    bootstrap_reqs: Iterable[Any] = (),
    is_decode_disagg: bool = False,
    get_waiting_storage_span: Optional[
        Callable[[Any], Optional[Tuple[int, int]]]
    ] = None,
) -> int:
    """Compute total pending + active uncached prefill tokens in the scheduler.

    Deduplicates requests by object identity across containers so a request
    present in both `chunked_reqs` / `prefill_launched_reqs` and `running_batch`
    is never double-counted.

    Returns 0 on disaggregated decode workers (`is_decode_disagg=True`), which
    do not execute prefill compute.
    """
    if is_decode_disagg:
        return 0

    total = 0
    seen_ids: set[int] = set()

    # 1. Active chunked prefill requests (remaining uncached tokens).
    for req in chunked_reqs:
        req_id = id(req)
        if req_id in seen_ids:
            continue
        seen_ids.add(req_id)
        total += req_uncached_prefill_tokens(req)

    # 2. Requests launched into an active prefill pass (e.g., overlap/PP).
    for req in prefill_launched_reqs:
        req_id = id(req)
        if req_id in seen_ids:
            continue
        seen_ids.add(req_id)
        total += req_uncached_prefill_tokens(req)

    # 3. Active prefill requests inside the running/current batch.
    for req in _active_prefill_reqs_from_batch(running_batch):
        req_id = id(req)
        if req_id in seen_ids:
            continue
        seen_ids.add(req_id)
        total += req_uncached_prefill_tokens(req)

    # 4. Queued requests awaiting prefill (waiting queue + PD bootstrap queue).
    for queue in (waiting_queue, bootstrap_reqs):
        for req in queue:
            req_id = id(req)
            if req_id in seen_ids:
                continue
            seen_ids.add(req_id)
            span = None
            if get_waiting_storage_span is not None:
                handle = getattr(req, "cache_request_handle", None)
                if handle is not None:
                    span = get_waiting_storage_span(handle)
            total += req_uncached_prefill_tokens(req, storage_span=span)

    return total
