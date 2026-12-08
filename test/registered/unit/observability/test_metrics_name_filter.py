"""Unit tests for Prometheus `?name[]=` metric filtering under MultiProcessCollector."""

import ast
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_REPO_ROOT = Path(__file__).resolve().parents[4]

_SUBPROCESS_FILTER_SCRIPT = textwrap.dedent(
    """
    import asyncio
    from prometheus_client import (
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        make_asgi_app,
        multiprocess,
    )

    queue_gauge = Gauge(
        "sglang:num_queue_reqs",
        "Queued requests",
        multiprocess_mode="mostrecent",
    )
    queue_gauge.set(7.0)

    running_gauge = Gauge(
        "sglang:num_running_reqs",
        "Running requests",
        multiprocess_mode="mostrecent",
    )
    running_gauge.set(3.0)

    prompt_counter = Counter(
        "sglang:prompt_tokens",
        "Prompt tokens processed",
    )
    prompt_counter.inc(42.0)

    e2e_hist = Histogram(
        "sglang:e2e_request_latency_seconds",
        "End-to-end request latency",
        buckets=(0.5, 1.0),
    )
    e2e_hist.observe(0.25)


    async def call_asgi(app, query_string: bytes):
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "path": "/metrics",
            "query_string": query_string,
            "headers": [],
        }
        await app(scope, receive, send)
        status = next(
            m["status"] for m in sent if m["type"] == "http.response.start"
        )
        body = b"".join(
            m.get("body", b"")
            for m in sent
            if m["type"] == "http.response.body"
        ).decode("utf-8")
        return status, body


    def sample_lines(body: str):
        return sorted(
            line for line in body.splitlines() if line and not line.startswith("#")
        )


    async def main():
        reg = CollectorRegistry(support_collectors_without_names=True)
        multiprocess.MultiProcessCollector(reg)
        app = make_asgi_app(registry=reg)

        legacy_reg = CollectorRegistry()
        multiprocess.MultiProcessCollector(legacy_reg)
        legacy_app = make_asgi_app(registry=legacy_reg)

        # 1. Unfiltered /metrics matches legacy CollectorRegistry() output.
        st, body = await call_asgi(app, b"")
        st_legacy, body_legacy = await call_asgi(legacy_app, b"")
        assert st == 200 and st_legacy == 200
        full_samples = sample_lines(body)
        assert full_samples == sample_lines(body_legacy), (
            full_samples,
            sample_lines(body_legacy),
        )
        assert "sglang:num_queue_reqs 7.0" in full_samples
        assert "sglang:num_running_reqs 3.0" in full_samples
        assert "sglang:prompt_tokens_total 42.0" in full_samples

        # 2. Single ?name[]= gauge filter returns ONLY that gauge, while
        #    legacy CollectorRegistry() returns an empty body (regression proof).
        st, body = await call_asgi(app, b"name[]=sglang:num_queue_reqs")
        assert st == 200
        assert sample_lines(body) == ["sglang:num_queue_reqs 7.0"], body

        st_old, body_old = await call_asgi(
            legacy_app, b"name[]=sglang:num_queue_reqs"
        )
        assert st_old == 200
        assert body_old == "", f"Expected empty body from legacy registry, got: {body_old!r}"

        # 3. Multiple ?name[]= with URL-encoded %3A and counter _total sample name.
        st, body = await call_asgi(
            app,
            b"name[]=sglang%3Anum_queue_reqs&name[]=sglang%3Aprompt_tokens_total",
        )
        assert st == 200
        assert sample_lines(body) == [
            "sglang:num_queue_reqs 7.0",
            "sglang:prompt_tokens_total 42.0",
        ], body

        # 4. Histogram sample-level filtering (_count only).
        st, body = await call_asgi(
            app, b"name[]=sglang:e2e_request_latency_seconds_count"
        )
        assert st == 200
        assert sample_lines(body) == [
            "sglang:e2e_request_latency_seconds_count 1.0"
        ], body

        # 5. Unknown metric name returns HTTP 200 with empty body.
        st, body = await call_asgi(app, b"name[]=does_not_exist")
        assert st == 200
        assert body == "", body

        # 6. Empty ?name[]= returns the full unfiltered payload.
        st, body = await call_asgi(app, b"name[]=")
        assert st == 200
        assert sample_lines(body) == full_samples, body


    asyncio.run(main())
    """
)

_SUBPROCESS_MIDDLEWARE_SCRIPT = textwrap.dedent(
    """
    import asyncio
    from types import SimpleNamespace
    from prometheus_client import Gauge

    try:
        from sglang.srt.entrypoints.server_utils import add_prometheus_middleware
    except ModuleNotFoundError:
        # Optional runtime deps not installed in minimal unit-test environments;
        # AST check covers the call sites unconditionally.
        raise SystemExit(0)

    g1 = Gauge("sglang:num_queue_reqs", "Queued reqs", multiprocess_mode="mostrecent")
    g1.set(5.0)
    g2 = Gauge("sglang:num_running_reqs", "Running reqs", multiprocess_mode="mostrecent")
    g2.set(2.0)

    app = SimpleNamespace(routes=[])
    add_prometheus_middleware(app)
    assert len(app.routes) == 1
    metrics_asgi = app.routes[0].app

    async def main():
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            sent.append(msg)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "path": "/metrics",
            "query_string": b"name[]=sglang:num_queue_reqs",
            "headers": [],
        }
        await metrics_asgi(scope, receive, send)
        status = next(
            m["status"] for m in sent if m["type"] == "http.response.start"
        )
        body = b"".join(
            m.get("body", b"")
            for m in sent
            if m["type"] == "http.response.body"
        ).decode("utf-8")
        assert status == 200
        assert "sglang:num_queue_reqs 5.0" in body, body
        assert "sglang:num_running_reqs" not in body, body

    asyncio.run(main())
    """
)


def _has_collector_registry_without_names(file_path: Path, func_name: str) -> bool:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Name)
                    and child.func.id == "CollectorRegistry"
                ):
                    for kw in child.keywords:
                        if (
                            kw.arg == "support_collectors_without_names"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                        ):
                            return True
    return False


class TestMetricsNameFilter(unittest.TestCase):
    def test_multiprocess_asgi_name_filtering(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            env["PROMETHEUS_MULTIPROC_DIR"] = tmpdir
            subprocess.run(
                [sys.executable, "-c", _SUBPROCESS_FILTER_SCRIPT],
                env=env,
                check=True,
                timeout=30,
            )

    def test_multiprocess_call_sites_enable_collectors_without_names(self):
        server_utils_path = (
            _REPO_ROOT / "python" / "sglang" / "srt" / "entrypoints" / "server_utils.py"
        )
        diffusion_metrics_path = (
            _REPO_ROOT
            / "python"
            / "sglang"
            / "multimodal_gen"
            / "runtime"
            / "observability"
            / "metrics.py"
        )
        self.assertTrue(
            _has_collector_registry_without_names(
                server_utils_path, "add_prometheus_middleware"
            )
        )
        self.assertTrue(
            _has_collector_registry_without_names(
                diffusion_metrics_path, "start_role_metrics_server"
            )
        )

        # When full SGLang runtime dependencies are installed (e.g., CI), also
        # verify server_utils.add_prometheus_middleware end-to-end in a child
        # process with PROMETHEUS_MULTIPROC_DIR configured before import.
        with tempfile.TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            env["PROMETHEUS_MULTIPROC_DIR"] = tmpdir
            subprocess.run(
                [sys.executable, "-c", _SUBPROCESS_MIDDLEWARE_SCRIPT],
                env=env,
                check=True,
                timeout=30,
            )


if __name__ == "__main__":
    unittest.main()
