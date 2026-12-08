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
"""Off-loop Prometheus `/metrics` scrape worker with TTL caching and coalescing.

In SGLang's default `/metrics` path, `prometheus_client.make_asgi_app` invokes
`MultiProcessCollector.collect()` synchronously on the FastAPI/Uvicorn `asyncio`
event loop (shared with `TokenizerManager.handle_loop`). High-frequency scrapes
(e.g., 20-40 Hz from load-aware routers) repeatedly parse all multiprocess mmap
`.db` files on the main thread, causing event-loop stalls and Python GIL
contention that degrade TTFT/TPOT.

This module provides `OffloadedMetricsScraper`, which runs
`CollectorRegistry(support_collectors_without_names=True)` +
`MultiProcessCollector` collection, `?name[]=` filtering, and exposition
formatting inside an isolated background subprocess (no GIL contention with
the main event loop), paired with a short TTL response cache and single-flight
request coalescing.

Note: This file is intentionally stdlib-only at module import time so it can also
be executed directly as a lightweight worker subprocess without importing the
full `sglang` package tree.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import gzip
import json
import logging
import os
import signal
import struct
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs

logger = logging.getLogger(__name__)

_HEADER_STRUCT = struct.Struct("!I")
_MAX_FRAME_BYTES = 128 * 1024 * 1024  # 128 MiB safety cap

# Track live worker PIDs for best-effort atexit cleanup without preventing GC
# of OffloadedMetricsScraper instances.
_LIVE_WORKER_PIDS: set[int] = set()
_ATEXIT_REGISTERED = False


def _cleanup_live_workers_atexit() -> None:
    for pid in list(_LIVE_WORKER_PIDS):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    _LIVE_WORKER_PIDS.clear()


def _register_worker_pid(pid: int) -> None:
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(_cleanup_live_workers_atexit)
        _ATEXIT_REGISTERED = True
    _LIVE_WORKER_PIDS.add(pid)


def _unregister_worker_pid(pid: Optional[int]) -> None:
    if pid is not None:
        _LIVE_WORKER_PIDS.discard(pid)


def collect_and_encode_metrics(
    multiproc_dir: Optional[str],
    *,
    names: Optional[Sequence[str]] = None,
    accept_header: str = "",
    want_gzip: bool = False,
) -> Tuple[int, List[Tuple[str, str]], bytes]:
    """Collect multiprocess Prometheus metrics, optionally filter, and encode."""
    from prometheus_client import CollectorRegistry, exposition, multiprocess

    registry: Any = CollectorRegistry(support_collectors_without_names=True)
    multiprocess.MultiProcessCollector(registry, path=multiproc_dir)
    if names:
        registry = registry.restricted_registry(names)

    encoder, content_type = exposition.choose_encoder(accept_header)
    body = encoder(registry)
    if isinstance(body, str):
        body = body.encode("utf-8")

    headers: List[Tuple[str, str]] = [("Content-Type", content_type)]
    if want_gzip:
        body = gzip.compress(body)
        headers.append(("Content-Encoding", "gzip"))
    headers.append(("Content-Length", str(len(body))))
    return 200, headers, body


# ---------------------------------------------------------------------------
# Subprocess framing helpers & worker entry point
# ---------------------------------------------------------------------------


def _read_exact_sync(stream: Any, n: int) -> bytes:
    chunks: List[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("Unexpected EOF reading from metrics worker stdin")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _write_frame_sync(stream: Any, payload: bytes) -> None:
    stream.write(_HEADER_STRUCT.pack(len(payload)))
    if payload:
        stream.write(payload)
    stream.flush()


def _worker_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Isolated subprocess worker for Prometheus multiprocess scraping."
    )
    parser.add_argument(
        "--multiproc-dir",
        default=None,
        help="Path to PROMETHEUS_MULTIPROC_DIR.",
    )
    args = parser.parse_args(argv)

    multiproc_dir = args.multiproc_dir or os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if multiproc_dir:
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = multiproc_dir

    # Reserve original stdout fd for binary protocol frames and redirect fd 1
    # to stderr so stray print() calls in third-party code cannot corrupt IPC.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "wb", buffering=0)
    stdin_buf = sys.stdin.buffer

    def _handle_term(_signum: int, _frame: Any) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)

    try:
        while True:
            len_bytes = stdin_buf.read(_HEADER_STRUCT.size)
            if not len_bytes:
                break
            if len(len_bytes) < _HEADER_STRUCT.size:
                break
            (req_len,) = _HEADER_STRUCT.unpack(len_bytes)
            if req_len > _MAX_FRAME_BYTES:
                raise ValueError(f"Request frame too large: {req_len}")
            req_raw = _read_exact_sync(stdin_buf, req_len)
            req = json.loads(req_raw.decode("utf-8"))

            try:
                status, headers, body = collect_and_encode_metrics(
                    multiproc_dir=multiproc_dir,
                    names=req.get("names"),
                    accept_header=req.get("accept", ""),
                    want_gzip=bool(req.get("gzip", False)),
                )
                meta = {"ok": True, "status": status, "headers": headers}
            except Exception as exc:
                meta = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                body = b""

            meta_bytes = json.dumps(meta).encode("utf-8")
            _write_frame_sync(proto_out, meta_bytes)
            _write_frame_sync(proto_out, body)
    except (EOFError, BrokenPipeError, SystemExit):
        pass
    finally:
        try:
            proto_out.close()
        except Exception:
            pass
    return 0


# ---------------------------------------------------------------------------
# Async scraper client with TTL cache, single-flight coalescing & ASGI app
# ---------------------------------------------------------------------------

_CacheKey = Tuple[Optional[Tuple[str, ...]], str, bool]
_ScrapeResponse = Tuple[int, List[Tuple[str, str]], bytes]


@dataclass
class _CacheEntry:
    timestamp: float
    response: _ScrapeResponse


class OffloadedMetricsScraper:
    """Offloads Prometheus multiprocess scrapes to a dedicated subprocess.

    Features:
    - Isolated child process (via `asyncio.create_subprocess_exec`) eliminates
      Python GIL contention and main event-loop blocking during `.db` parsing.
    - Short TTL response cache (default 100 ms) coalesces 20-40 Hz burst
      scrapes into bounded subprocess work.
    - Single-flight coalescing ensures concurrent cold/expired requests for the
      same `(names, accept, gzip)` key share a single worker scrape.
    - Supports `?name[]=` metric family filtering before serialization.
    - Automatic worker restart on unexpected crash or timeout, plus graceful
      shutdown via `aclose()`.
    """

    def __init__(
        self,
        multiproc_dir: Optional[str] = None,
        *,
        cache_ttl_ms: float = 100.0,
        scrape_timeout_s: float = 10.0,
        max_cache_entries: int = 64,
        worker_env: Optional[Dict[str, str]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._multiproc_dir = multiproc_dir or os.environ.get(
            "PROMETHEUS_MULTIPROC_DIR"
        )
        self._cache_ttl_s = max(0.0, float(cache_ttl_ms)) / 1000.0
        self._scrape_timeout_s = max(0.1, float(scrape_timeout_s))
        self._max_cache_entries = max(1, int(max_cache_entries))
        self._worker_env = dict(worker_env) if worker_env is not None else None
        self._clock = clock

        self._cache: OrderedDict[_CacheKey, _CacheEntry] = OrderedDict()
        self._inflight: Dict[_CacheKey, asyncio.Task[_ScrapeResponse]] = {}
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._worker_lock: Optional[asyncio.Lock] = None
        self._worker_lock_loop: Optional[asyncio.AbstractEventLoop] = None
        self._closed = False

        # Observability / test counters
        self.worker_scrapes: int = 0
        self.cache_hits: int = 0
        self.worker_restarts: int = 0

    @property
    def worker_pid(self) -> Optional[int]:
        if self._proc is not None and self._proc.returncode is None:
            return self._proc.pid
        return None

    def _get_worker_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._worker_lock is None or self._worker_lock_loop is not loop:
            self._worker_lock = asyncio.Lock()
            self._worker_lock_loop = loop
        return self._worker_lock

    def _normalize_key(
        self,
        names: Optional[Sequence[str]],
        accept_header: str,
        accept_encoding: str,
    ) -> _CacheKey:
        norm_names = tuple(sorted(set(names))) if names else None
        want_gzip = "gzip" in accept_encoding.lower()
        return (norm_names, accept_header, want_gzip)

    def _get_cached(self, key: _CacheKey) -> Optional[_ScrapeResponse]:
        if self._cache_ttl_s <= 0.0:
            return None
        entry = self._cache.get(key)
        if entry is None:
            return None
        if (self._clock() - entry.timestamp) < self._cache_ttl_s:
            self._cache.move_to_end(key)
            self.cache_hits += 1
            return entry.response
        del self._cache[key]
        return None

    def _put_cached(self, key: _CacheKey, response: _ScrapeResponse) -> None:
        if self._cache_ttl_s <= 0.0 or response[0] != 200:
            return
        self._cache[key] = _CacheEntry(timestamp=self._clock(), response=response)
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_cache_entries:
            self._cache.popitem(last=False)

    async def start(self) -> None:
        """Eagerly start the background worker subprocess."""
        async with self._get_worker_lock():
            await self._ensure_worker_locked()

    async def _ensure_worker_locked(self) -> asyncio.subprocess.Process:
        if self._closed:
            raise RuntimeError("OffloadedMetricsScraper is closed")

        if self._proc is not None and self._proc.returncode is None:
            return self._proc

        if self._proc is not None:
            # Previous worker exited unexpectedly; reap and record restart.
            await self._terminate_worker_locked()
            self.worker_restarts += 1

        multiproc_dir = self._multiproc_dir or os.environ.get(
            "PROMETHEUS_MULTIPROC_DIR"
        )
        env = os.environ.copy()
        if self._worker_env:
            env.update(self._worker_env)
        if multiproc_dir:
            env["PROMETHEUS_MULTIPROC_DIR"] = multiproc_dir

        cmd = [sys.executable, os.path.abspath(__file__)]
        if multiproc_dir:
            cmd.extend(["--multiproc-dir", multiproc_dir])

        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=None,
            env=env,
        )
        if self._proc.pid is not None:
            _register_worker_pid(self._proc.pid)
        return self._proc

    async def _terminate_worker_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        pid = proc.pid
        try:
            if proc.stdin is not None and not proc.stdin.is_closing():
                proc.stdin.close()
            if proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        proc.kill()
                        await proc.wait()
        except ProcessLookupError:
            pass
        finally:
            _unregister_worker_pid(pid)

    async def _rpc_once_locked(
        self,
        proc: asyncio.subprocess.Process,
        key: _CacheKey,
    ) -> _ScrapeResponse:
        norm_names, accept_header, want_gzip = key
        assert proc.stdin is not None and proc.stdout is not None

        req_payload = json.dumps(
            {
                "names": list(norm_names) if norm_names is not None else None,
                "accept": accept_header,
                "gzip": want_gzip,
            }
        ).encode("utf-8")

        proc.stdin.write(_HEADER_STRUCT.pack(len(req_payload)) + req_payload)
        await proc.stdin.drain()

        meta_len_bytes = await proc.stdout.readexactly(_HEADER_STRUCT.size)
        (meta_len,) = _HEADER_STRUCT.unpack(meta_len_bytes)
        if meta_len > _MAX_FRAME_BYTES:
            raise ValueError(f"Metadata frame too large: {meta_len}")
        meta_raw = await proc.stdout.readexactly(meta_len)
        meta = json.loads(meta_raw.decode("utf-8"))

        body_len_bytes = await proc.stdout.readexactly(_HEADER_STRUCT.size)
        (body_len,) = _HEADER_STRUCT.unpack(body_len_bytes)
        if body_len > _MAX_FRAME_BYTES:
            raise ValueError(f"Body frame too large: {body_len}")
        body = await proc.stdout.readexactly(body_len) if body_len > 0 else b""

        self.worker_scrapes += 1

        if not meta.get("ok"):
            err_msg = meta.get("error", "unknown worker error")
            logger.warning("Offloaded metrics worker scrape error: %s", err_msg)
            err_body = f"Metrics scrape error: {err_msg}\n".encode("utf-8")
            return (
                500,
                [
                    ("Content-Type", "text/plain; charset=utf-8"),
                    ("Content-Length", str(len(err_body))),
                ],
                err_body,
            )

        status = int(meta["status"])
        headers = [(str(k), str(v)) for k, v in meta["headers"]]
        return status, headers, body

    async def _fetch_from_worker(self, key: _CacheKey) -> _ScrapeResponse:
        last_exc: Optional[BaseException] = None
        async with self._get_worker_lock():
            for attempt in range(2):
                # Re-check cache after acquiring lock in case a concurrent
                # request just populated it.
                cached = self._get_cached(key)
                if cached is not None:
                    return cached

                try:
                    proc = await self._ensure_worker_locked()
                    response = await asyncio.wait_for(
                        self._rpc_once_locked(proc, key),
                        timeout=self._scrape_timeout_s,
                    )
                    self._put_cached(key, response)
                    return response
                except (
                    asyncio.IncompleteReadError,
                    asyncio.TimeoutError,
                    BrokenPipeError,
                    ConnectionResetError,
                    EOFError,
                    OSError,
                ) as exc:
                    last_exc = exc
                    logger.warning(
                        "Offloaded metrics worker failed on attempt %d (%s: %s); restarting worker.",
                        attempt + 1,
                        type(exc).__name__,
                        exc,
                    )
                    await self._terminate_worker_locked()
                    if self._closed:
                        break
                    self.worker_restarts += 1

        err_body = (
            f"Metrics scrape worker unavailable: {type(last_exc).__name__}: {last_exc}\n"
            if last_exc is not None
            else "Metrics scrape worker unavailable\n"
        ).encode("utf-8")
        return (
            503,
            [
                ("Content-Type", "text/plain; charset=utf-8"),
                ("Content-Length", str(len(err_body))),
            ],
            err_body,
        )

    async def _run_single_flight(self, key: _CacheKey) -> _ScrapeResponse:
        try:
            return await self._fetch_from_worker(key)
        finally:
            self._inflight.pop(key, None)

    async def scrape(
        self,
        *,
        names: Optional[Sequence[str]] = None,
        accept_header: str = "",
        accept_encoding: str = "",
    ) -> _ScrapeResponse:
        """Fetch a Prometheus exposition snapshot off the event loop."""
        if self._closed:
            err_body = b"Metrics scraper is shutting down\n"
            return (
                503,
                [
                    ("Content-Type", "text/plain; charset=utf-8"),
                    ("Content-Length", str(len(err_body))),
                ],
                err_body,
            )

        key = self._normalize_key(names, accept_header, accept_encoding)
        cached = self._get_cached(key)
        if cached is not None:
            return cached

        task = self._inflight.get(key)
        if task is None:
            task = asyncio.create_task(self._run_single_flight(key))
            self._inflight[key] = task

        return await asyncio.shield(task)

    async def aclose(self) -> None:
        """Gracefully shut down the background worker subprocess."""
        self._closed = True
        pending = list(self._inflight.values())
        self._inflight.clear()
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        async with self._get_worker_lock():
            await self._terminate_worker_locked()
        self._cache.clear()

    def as_asgi_app(self) -> Callable[..., Any]:
        """Return an ASGI 3.0 application serving `/metrics`."""

        async def _metrics_asgi_app(
            scope: Dict[str, Any], receive: Any, send: Any
        ) -> None:
            scope_type = scope.get("type")
            if scope_type == "lifespan":
                while True:
                    message = await receive()
                    msg_type = message.get("type")
                    if msg_type == "lifespan.startup":
                        await send({"type": "lifespan.startup.complete"})
                    elif msg_type == "lifespan.shutdown":
                        await self.aclose()
                        await send({"type": "lifespan.shutdown.complete"})
                        return
                return

            if scope_type != "http":
                return

            method = scope.get("method", "GET").upper()
            if method not in ("GET", "HEAD"):
                body = b"Method Not Allowed"
                await send(
                    {
                        "type": "http.response.start",
                        "status": 405,
                        "headers": [
                            (b"content-type", b"text/plain; charset=utf-8"),
                            (b"allow", b"GET, HEAD"),
                            (b"content-length", str(len(body)).encode("latin-1")),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return

            query_raw = scope.get("query_string", b"")
            query_str = (
                query_raw.decode("latin-1")
                if isinstance(query_raw, (bytes, bytearray))
                else str(query_raw)
            )
            params = parse_qs(query_str)
            names = params.get("name[]")

            accept_header = ""
            accept_encoding = ""
            for raw_k, raw_v in scope.get("headers", ()):
                k = (
                    raw_k.lower()
                    if isinstance(raw_k, (bytes, bytearray))
                    else str(raw_k).lower().encode("latin-1")
                )
                v = (
                    raw_v.decode("latin-1")
                    if isinstance(raw_v, (bytes, bytearray))
                    else str(raw_v)
                )
                if k == b"accept":
                    accept_header = v
                elif k == b"accept-encoding":
                    accept_encoding = v

            status, headers, body = await self.scrape(
                names=names,
                accept_header=accept_header,
                accept_encoding=accept_encoding,
            )
            encoded_headers = [
                (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers
            ]
            await send(
                {
                    "type": "http.response.start",
                    "status": status,
                    "headers": encoded_headers,
                }
            )
            await send(
                {
                    "type": "http.response.body",
                    "body": b"" if method == "HEAD" else body,
                }
            )

        return _metrics_asgi_app


if __name__ == "__main__":
    sys.exit(_worker_main())
