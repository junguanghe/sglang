"""Unit tests for off-loop Prometheus /metrics scraping, TTL caching, and ?name[]= filtering."""

import asyncio
import gzip
import json
import os
import signal
import tempfile
import time
import unittest
from pathlib import Path

from sglang.srt.observability import metrics_scrape_offload as offload_mod
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


# Minimal pure-Python prometheus_client>=0.25.0 test double written into a temp
# dir so the real worker subprocess exercises the exact production import,
# CollectorRegistry(support_collectors_without_names=True), and collect path
# even in minimal stdlib-only test environments.
_FAKE_PROM_INIT = """
from . import exposition, metrics_core, multiprocess
from .registry import CollectorRegistry
"""

_FAKE_PROM_REGISTRY = """
import copy


class _RestrictedRegistry:
    def __init__(self, names, collectors):
        self._names = set(names)
        self._collectors = collectors

    def collect(self):
        for collector in self._collectors:
            for metric in collector.collect():
                if metric.name in self._names or (
                    metric.type == "counter"
                    and f"{metric.name}_total" in self._names
                ):
                    yield metric
                    continue
                samples = [s for s in metric.samples if s.name in self._names]
                if samples:
                    m = copy.copy(metric)
                    m.samples = samples
                    yield m


class CollectorRegistry:
    def __init__(self, auto_describe=False, *, support_collectors_without_names=False):
        self._support_without_names = support_collectors_without_names
        self._collectors_without_names = []
        self._names_to_collectors = {}

    def register(self, collector):
        names = []
        if hasattr(collector, "describe"):
            names = [m.name for m in collector.describe()]
        if not names:
            self._collectors_without_names.append(collector)
        else:
            for name in names:
                self._names_to_collectors[name] = collector

    def collect(self):
        seen = set()
        for collector in list(self._names_to_collectors.values()) + list(
            self._collectors_without_names
        ):
            if id(collector) in seen:
                continue
            seen.add(id(collector))
            yield from collector.collect()

    def restricted_registry(self, names):
        collectors = []
        seen = set()
        for name in names:
            c = self._names_to_collectors.get(name)
            if c is not None and id(c) not in seen:
                seen.add(id(c))
                collectors.append(c)
        if self._support_without_names:
            for c in self._collectors_without_names:
                if id(c) not in seen:
                    seen.add(id(c))
                    collectors.append(c)
        return _RestrictedRegistry(names, collectors)
"""

_FAKE_PROM_METRICS_CORE = """
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Sample:
    name: str
    labels: Dict[str, str]
    value: float


@dataclass
class Metric:
    name: str
    documentation: str
    type: str
    unit: str = ""
    samples: List[Sample] = field(default_factory=list)
"""

_FAKE_PROM_MULTIPROCESS = """
import json
import os
import time
from .metrics_core import Metric, Sample


class MultiProcessCollector:
    def __init__(self, registry, path=None):
        self._path = path or os.environ.get("PROMETHEUS_MULTIPROC_DIR")
        if not self._path or not os.path.isdir(self._path):
            raise ValueError("PROMETHEUS_MULTIPROC_DIR is not set or not a directory")
        if registry is not None:
            registry.register(self)

    def collect(self):
        # Optional simulated CPU-bound work (holding the worker's Python GIL)
        # to verify the parent asyncio event loop stays completely unblocked.
        burn_ms = float(os.environ.get("FAKE_PROM_CPU_BURN_MS", "0"))
        if burn_ms > 0:
            deadline = time.perf_counter() + burn_ms / 1000.0
            x = 0
            while time.perf_counter() < deadline:
                x += 1

        # Optional stray stdout print to verify worker protocol framing stays
        # immune to stdout pollution.
        if os.environ.get("FAKE_PROM_PRINT_NOISE") == "1":
            print("NOISY_STDOUT_WARNING_FROM_COLLECTOR")

        data_file = os.path.join(self._path, "metrics.json")
        if not os.path.exists(data_file):
            return []
        with open(data_file, "r", encoding="utf-8") as f:
            raw = json.load(f)

        families = []
        for item in raw:
            m = Metric(
                name=item["name"],
                documentation=item.get("doc", ""),
                type=item.get("type", "gauge"),
            )
            for s in item.get("samples", []):
                m.samples.append(
                    Sample(name=s["name"], labels=s.get("labels", {}), value=float(s["value"]))
                )
            families.append(m)
        return families
"""

_FAKE_PROM_EXPOSITION = """
CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"
CONTENT_TYPE_OPENMETRICS = "application/openmetrics-text; version=1.0.0; charset=utf-8"


def generate_latest(registry):
    lines = []
    for metric in registry.collect():
        lines.append(f"# HELP {metric.name} {metric.documentation}")
        lines.append(f"# TYPE {metric.name} {metric.type}")
        for sample in metric.samples:
            if sample.labels:
                lbl = ",".join(f'{k}="{v}"' for k, v in sorted(sample.labels.items()))
                lines.append(f"{sample.name}{{{lbl}}} {sample.value}")
            else:
                lines.append(f"{sample.name} {sample.value}")
    return ("\\n".join(lines) + ("\\n" if lines else "")).encode("utf-8")


def choose_encoder(accept_header=""):
    if "application/openmetrics-text" in (accept_header or ""):
        return generate_latest, CONTENT_TYPE_OPENMETRICS
    return generate_latest, CONTENT_TYPE_LATEST
"""


def _install_fake_prometheus_dir(root: Path) -> Path:
    pkg = root / "prometheus_client"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(_FAKE_PROM_INIT, encoding="utf-8")
    (pkg / "registry.py").write_text(_FAKE_PROM_REGISTRY, encoding="utf-8")
    (pkg / "metrics_core.py").write_text(_FAKE_PROM_METRICS_CORE, encoding="utf-8")
    (pkg / "multiprocess.py").write_text(_FAKE_PROM_MULTIPROCESS, encoding="utf-8")
    (pkg / "exposition.py").write_text(_FAKE_PROM_EXPOSITION, encoding="utf-8")
    return root


def _write_metrics_fixture(multiproc_dir: Path, queue_val: float = 7.0) -> None:
    payload = [
        {
            "name": "sglang:num_queue_reqs",
            "doc": "Queued requests",
            "type": "gauge",
            "samples": [
                {
                    "name": "sglang:num_queue_reqs",
                    "labels": {"model_name": "qwen"},
                    "value": queue_val,
                }
            ],
        },
        {
            "name": "sglang:num_running_reqs",
            "doc": "Running requests",
            "type": "gauge",
            "samples": [
                {
                    "name": "sglang:num_running_reqs",
                    "labels": {"model_name": "qwen"},
                    "value": 3.0,
                }
            ],
        },
        {
            "name": "sglang:prompt_tokens",
            "doc": "Prompt tokens total",
            "type": "counter",
            "samples": [
                {
                    "name": "sglang:prompt_tokens_total",
                    "labels": {"model_name": "qwen"},
                    "value": 4096.0,
                }
            ],
        },
        {
            "name": "sglang:e2e_request_latency_seconds",
            "doc": "E2E latency histogram",
            "type": "histogram",
            "samples": [
                {
                    "name": "sglang:e2e_request_latency_seconds_bucket",
                    "labels": {"le": "1.0"},
                    "value": 10.0,
                },
                {
                    "name": "sglang:e2e_request_latency_seconds_count",
                    "labels": {},
                    "value": 10.0,
                },
                {
                    "name": "sglang:e2e_request_latency_seconds_sum",
                    "labels": {},
                    "value": 4.2,
                },
            ],
        },
        {
            "name": "sglang:kv_cache_unused_noisy_metric",
            "doc": "Large unrelated metric",
            "type": "gauge",
            "samples": [
                {
                    "name": "sglang:kv_cache_unused_noisy_metric",
                    "labels": {},
                    "value": 999.0,
                }
            ],
        },
    ]
    (multiproc_dir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")


async def _call_asgi(
    asgi_app,
    *,
    method: str = "GET",
    query_string: bytes = b"",
    headers=(),
):
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "path": "/metrics",
        "query_string": query_string,
        "headers": list(headers),
    }
    await asgi_app(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    resp_headers = {
        k.decode("latin-1").lower(): v.decode("latin-1")
        for k, v in start.get("headers", [])
    }
    return start["status"], resp_headers, body


class TestOffloadedMetricsScraper(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.fake_pkg_root = _install_fake_prometheus_dir(self.root / "fake_site")
        self.multiproc_dir = self.root / "prom_mp"
        self.multiproc_dir.mkdir()
        _write_metrics_fixture(self.multiproc_dir, queue_val=7.0)

    def tearDown(self):
        self._tmpdir.cleanup()

    def _worker_env(self, extra=None):
        py_path = str(self.fake_pkg_root)
        if os.environ.get("PYTHONPATH"):
            py_path = f"{py_path}{os.pathsep}{os.environ['PYTHONPATH']}"
        env = {"PYTHONPATH": py_path}
        if extra:
            env.update(extra)
        return env

    async def test_event_loop_unblocked_during_cpu_heavy_scrape(self):
        scraper = offload_mod.OffloadedMetricsScraper(
            multiproc_dir=str(self.multiproc_dir),
            cache_ttl_ms=0.0,
            worker_env=self._worker_env({"FAKE_PROM_CPU_BURN_MS": "150"}),
        )
        try:
            await scraper.start()
            self.assertIsNotNone(scraper.worker_pid)
            self.assertNotEqual(scraper.worker_pid, os.getpid())

            # Measure main asyncio event-loop responsiveness while the worker
            # burns CPU for 150ms per scrape (two back-to-back scrapes = ~300ms).
            tick_gaps_ms = []
            stop_event = asyncio.Event()

            async def _ticker():
                last = time.perf_counter()
                while not stop_event.is_set():
                    await asyncio.sleep(0.005)
                    now = time.perf_counter()
                    tick_gaps_ms.append((now - last) * 1000.0)
                    last = now

            ticker_task = asyncio.create_task(_ticker())
            try:
                status1, _, body1 = await scraper.scrape()
                status2, _, body2 = await scraper.scrape()
            finally:
                stop_event.set()
                await ticker_task

            self.assertEqual(status1, 200)
            self.assertEqual(status2, 200)
            self.assertIn(b"sglang:num_queue_reqs", body1)
            self.assertIn(b"sglang:num_queue_reqs", body2)
            # Without offloading, a 150ms CPU burn would stall ticks by >= 150ms.
            self.assertGreater(len(tick_gaps_ms), 10)
            self.assertLess(
                max(tick_gaps_ms),
                80.0,
                f"Main event loop stalled during offloaded scrape: max gap {max(tick_gaps_ms):.1f}ms",
            )
        finally:
            await scraper.aclose()

    async def test_ttl_cache_coalesces_burst_and_expires(self):
        fake_now = [100.0]

        scraper = offload_mod.OffloadedMetricsScraper(
            multiproc_dir=str(self.multiproc_dir),
            cache_ttl_ms=100.0,
            worker_env=self._worker_env({"FAKE_PROM_CPU_BURN_MS": "40"}),
            clock=lambda: fake_now[0],
        )
        try:
            # 12 concurrent cold scrapes should coalesce into exactly 1 worker RPC.
            results = await asyncio.gather(*(scraper.scrape() for _ in range(12)))
            self.assertEqual(scraper.worker_scrapes, 1)
            for status, _, body in results:
                self.assertEqual(status, 200)
                self.assertIn(b'sglang:num_queue_reqs{model_name="qwen"} 7.0', body)

            # Mutate underlying file while still inside TTL -> cached snapshot served.
            _write_metrics_fixture(self.multiproc_dir, queue_val=42.0)
            fake_now[0] += 0.05  # 50ms < 100ms TTL
            status, _, body = await scraper.scrape()
            self.assertEqual(status, 200)
            self.assertEqual(scraper.worker_scrapes, 1)
            self.assertGreaterEqual(scraper.cache_hits, 1)
            self.assertIn(b"7.0", body)

            # Advance clock past TTL -> refreshes from worker.
            fake_now[0] += 0.06  # total 110ms > 100ms TTL
            status, _, body = await scraper.scrape()
            self.assertEqual(status, 200)
            self.assertEqual(scraper.worker_scrapes, 2)
            self.assertIn(b'sglang:num_queue_reqs{model_name="qwen"} 42.0', body)
        finally:
            await scraper.aclose()

    async def test_single_flight_cancellation_isolation(self):
        scraper = offload_mod.OffloadedMetricsScraper(
            multiproc_dir=str(self.multiproc_dir),
            cache_ttl_ms=100.0,
            worker_env=self._worker_env({"FAKE_PROM_CPU_BURN_MS": "120"}),
        )
        try:
            await scraper.start()
            t1 = asyncio.create_task(scraper.scrape())
            t2 = asyncio.create_task(scraper.scrape())
            await asyncio.sleep(0.02)
            t1.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t1
            status, _, body = await t2
            self.assertEqual(status, 200)
            self.assertIn(b"sglang:num_queue_reqs", body)
            self.assertEqual(scraper.worker_scrapes, 1)
        finally:
            await scraper.aclose()

    async def test_name_filtering_and_cache_key_normalization_via_asgi(self):
        scraper = offload_mod.OffloadedMetricsScraper(
            multiproc_dir=str(self.multiproc_dir),
            cache_ttl_ms=500.0,
            worker_env=self._worker_env(),
        )
        asgi_app = scraper.as_asgi_app()
        try:
            status, headers, body = await _call_asgi(
                asgi_app,
                query_string=(
                    b"name[]=sglang:num_queue_reqs"
                    b"&name[]=sglang:prompt_tokens_total"
                    b"&name[]=sglang:e2e_request_latency_seconds_count"
                ),
            )
            self.assertEqual(status, 200)
            self.assertIn("text/plain", headers["content-type"])
            text = body.decode("utf-8")
            self.assertIn("sglang:num_queue_reqs", text)
            self.assertIn("sglang:prompt_tokens_total", text)
            self.assertIn("sglang:e2e_request_latency_seconds_count", text)
            self.assertNotIn("sglang:e2e_request_latency_seconds_bucket", text)
            self.assertNotIn("sglang:num_running_reqs", text)
            self.assertNotIn("sglang:kv_cache_unused_noisy_metric", text)
            self.assertEqual(scraper.worker_scrapes, 1)

            # Same names in different order (with duplicate) should hit TTL cache.
            status2, _, body2 = await _call_asgi(
                asgi_app,
                query_string=(
                    b"name[]=sglang:e2e_request_latency_seconds_count"
                    b"&name[]=sglang:num_queue_reqs"
                    b"&name[]=sglang:prompt_tokens_total"
                    b"&name[]=sglang:num_queue_reqs"
                ),
            )
            self.assertEqual(status2, 200)
            self.assertEqual(body2, body)
            self.assertEqual(scraper.worker_scrapes, 1)
            self.assertGreaterEqual(scraper.cache_hits, 1)
        finally:
            await scraper.aclose()

    async def test_asgi_gzip_head_and_method_not_allowed(self):
        scraper = offload_mod.OffloadedMetricsScraper(
            multiproc_dir=str(self.multiproc_dir),
            cache_ttl_ms=500.0,
            worker_env=self._worker_env(),
        )
        asgi_app = scraper.as_asgi_app()
        try:
            status, headers, body = await _call_asgi(
                asgi_app,
                headers=[(b"accept-encoding", b"gzip, deflate")],
            )
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("content-encoding"), "gzip")
            decompressed = gzip.decompress(body).decode("utf-8")
            self.assertIn("sglang:num_queue_reqs", decompressed)

            # HEAD returns 200 with empty body and content-length header.
            head_status, head_headers, head_body = await _call_asgi(
                asgi_app, method="HEAD"
            )
            self.assertEqual(head_status, 200)
            self.assertEqual(head_body, b"")
            self.assertGreater(int(head_headers["content-length"]), 0)

            # POST returns 405 Method Not Allowed.
            post_status, post_headers, _ = await _call_asgi(asgi_app, method="POST")
            self.assertEqual(post_status, 405)
            self.assertIn("GET", post_headers.get("allow", ""))
        finally:
            await scraper.aclose()

    async def test_worker_crash_restarts_and_recovers(self):
        scraper = offload_mod.OffloadedMetricsScraper(
            multiproc_dir=str(self.multiproc_dir),
            cache_ttl_ms=0.0,
            worker_env=self._worker_env(),
        )
        try:
            status1, _, body1 = await scraper.scrape()
            self.assertEqual(status1, 200)
            self.assertIn(b"sglang:num_queue_reqs", body1)
            old_pid = scraper.worker_pid
            self.assertIsNotNone(old_pid)

            # Simulate unexpected worker crash (SIGKILL).
            os.kill(old_pid, signal.SIGKILL)
            # Give the OS a moment to deliver SIGKILL.
            await asyncio.sleep(0.05)

            status2, _, body2 = await scraper.scrape()
            self.assertEqual(status2, 200)
            self.assertIn(b"sglang:num_queue_reqs", body2)
            new_pid = scraper.worker_pid
            self.assertIsNotNone(new_pid)
            self.assertNotEqual(new_pid, old_pid)
            self.assertGreaterEqual(scraper.worker_restarts, 1)
        finally:
            await scraper.aclose()

    async def test_graceful_shutdown_and_lifespan(self):
        scraper = offload_mod.OffloadedMetricsScraper(
            multiproc_dir=str(self.multiproc_dir),
            cache_ttl_ms=100.0,
            worker_env=self._worker_env(),
        )
        asgi_app = scraper.as_asgi_app()

        status, _, _ = await scraper.scrape()
        self.assertEqual(status, 200)
        pid = scraper.worker_pid
        self.assertIsNotNone(pid)

        # Drive ASGI lifespan shutdown.
        events = iter(
            [
                {"type": "lifespan.startup"},
                {"type": "lifespan.shutdown"},
            ]
        )
        sent = []

        async def receive():
            return next(events)

        async def send(msg):
            sent.append(msg)

        await asgi_app({"type": "lifespan"}, receive, send)
        self.assertEqual(
            [m["type"] for m in sent],
            ["lifespan.startup.complete", "lifespan.shutdown.complete"],
        )
        self.assertIsNone(scraper.worker_pid)

        # Process should no longer be alive.
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

        # Scraping after shutdown returns 503 cleanly without respawning.
        post_status, _, _ = await scraper.scrape()
        self.assertEqual(post_status, 503)
        self.assertIsNone(scraper.worker_pid)

    async def test_bounded_cache_eviction(self):
        scraper = offload_mod.OffloadedMetricsScraper(
            multiproc_dir=str(self.multiproc_dir),
            cache_ttl_ms=5000.0,
            max_cache_entries=2,
            worker_env=self._worker_env(),
        )
        try:
            await scraper.scrape(names=["sglang:num_queue_reqs"])
            await scraper.scrape(names=["sglang:num_running_reqs"])
            await scraper.scrape(names=["sglang:prompt_tokens"])
            self.assertEqual(len(scraper._cache), 2)
            # First key was evicted, so requesting it triggers a fresh scrape.
            before = scraper.worker_scrapes
            await scraper.scrape(names=["sglang:num_queue_reqs"])
            self.assertEqual(scraper.worker_scrapes, before + 1)
        finally:
            await scraper.aclose()

    async def test_cache_disabled_when_ttl_zero(self):
        scraper = offload_mod.OffloadedMetricsScraper(
            multiproc_dir=str(self.multiproc_dir),
            cache_ttl_ms=0.0,
            worker_env=self._worker_env(),
        )
        try:
            s1, _, b1 = await scraper.scrape()
            self.assertEqual(s1, 200)
            self.assertIn(b"7.0", b1)
            _write_metrics_fixture(self.multiproc_dir, queue_val=19.0)
            s2, _, b2 = await scraper.scrape()
            self.assertEqual(s2, 200)
            self.assertIn(b"19.0", b2)
            self.assertEqual(scraper.worker_scrapes, 2)
            self.assertEqual(scraper.cache_hits, 0)
        finally:
            await scraper.aclose()

    async def test_stdout_pollution_isolated_from_protocol(self):
        scraper = offload_mod.OffloadedMetricsScraper(
            multiproc_dir=str(self.multiproc_dir),
            cache_ttl_ms=0.0,
            worker_env=self._worker_env({"FAKE_PROM_PRINT_NOISE": "1"}),
        )
        try:
            status, _, body = await scraper.scrape()
            self.assertEqual(status, 200)
            self.assertIn(b"sglang:num_queue_reqs", body)
            self.assertNotIn(b"NOISY_STDOUT_WARNING_FROM_COLLECTOR", body)
        finally:
            await scraper.aclose()

    async def test_scrape_timeout_restarts_worker_and_returns_503(self):
        scraper = offload_mod.OffloadedMetricsScraper(
            multiproc_dir=str(self.multiproc_dir),
            cache_ttl_ms=0.0,
            scrape_timeout_s=0.1,
            worker_env=self._worker_env({"FAKE_PROM_CPU_BURN_MS": "600"}),
        )
        try:
            status, _, body = await scraper.scrape()
            self.assertEqual(status, 503)
            self.assertIn(b"TimeoutError", body)
            self.assertGreaterEqual(scraper.worker_restarts, 1)
        finally:
            await scraper.aclose()


if __name__ == "__main__":
    unittest.main()
