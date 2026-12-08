"""Unit tests for the `sglang:num_prefill_inflight_tokens` scheduler gauge."""

import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parents[4]

try:
    from sglang.srt.observability import prefill_inflight_tokens as pit
except ModuleNotFoundError:
    _MOD_PATH = (
        _REPO_ROOT
        / "python"
        / "sglang"
        / "srt"
        / "observability"
        / "prefill_inflight_tokens.py"
    )
    _SPEC = importlib.util.spec_from_file_location(
        "prefill_inflight_tokens", str(_MOD_PATH)
    )
    assert _SPEC is not None and _SPEC.loader is not None
    pit = importlib.util.module_from_spec(_SPEC)
    sys.modules["prefill_inflight_tokens"] = pit
    _SPEC.loader.exec_module(pit)

try:
    from sglang.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=2, suite="base-a-test-cpu")
except Exception:
    pass


class _FakeForwardMode:
    def __init__(self, *, extend: bool = False, mixed: bool = False, decode: bool = False):
        self._extend = extend
        self._mixed = mixed
        self._decode = decode

    def is_extend(self) -> bool:
        return self._extend

    def is_mixed(self) -> bool:
        return self._mixed

    def is_decode(self) -> bool:
        return self._decode


EXTEND_MODE = _FakeForwardMode(extend=True)
MIXED_MODE = _FakeForwardMode(extend=True, mixed=True)
DECODE_MODE = _FakeForwardMode(decode=True)


def _req(
    prompt_len: int,
    *,
    output_len: int = 0,
    prefix_len: int = 0,
    num_matched_prefix_tokens: int = 0,
    prefix_indices=None,
    finished: bool = False,
    handle=None,
):
    return SimpleNamespace(
        origin_input_ids=[0] * prompt_len,
        output_ids=[1] * output_len,
        seqlen=prompt_len + output_len,
        prefix_len=prefix_len,
        num_matched_prefix_tokens=num_matched_prefix_tokens,
        prefix_indices=prefix_indices,
        finished=lambda: finished,
        cache_request_handle=handle,
    )


def _batch(reqs, *, forward_mode=EXTEND_MODE, decoding_reqs=None):
    return SimpleNamespace(
        reqs=list(reqs),
        forward_mode=forward_mode,
        decoding_reqs=list(decoding_reqs) if decoding_reqs is not None else None,
    )


class TestPrefillInflightTokens(unittest.TestCase):
    def test_empty_scheduler_is_zero(self):
        self.assertEqual(
            pit.compute_prefill_inflight_tokens(
                waiting_queue=[],
                running_batch=_batch([], forward_mode=DECODE_MODE),
                chunked_reqs=[],
                prefill_launched_reqs=[],
            ),
            0,
        )
        self.assertEqual(pit.compute_prefill_inflight_tokens(), 0)

    def test_waiting_only_counts_all_pending_tokens(self):
        waiting = [
            _req(512),
            _req(1024),
            # Retracted request back in waiting_queue must re-prefill origin + output.
            _req(200, output_len=50),
        ]
        self.assertEqual(
            pit.compute_prefill_inflight_tokens(
                waiting_queue=waiting,
                running_batch=_batch([], forward_mode=DECODE_MODE),
            ),
            512 + 1024 + 250,
        )

    def test_running_only_extend_mixed_decode_and_completed(self):
        # Active EXTEND batch
        r1 = _req(1024)
        r2 = _req(2048)
        self.assertEqual(
            pit.compute_prefill_inflight_tokens(
                running_batch=_batch([r1, r2], forward_mode=EXTEND_MODE)
            ),
            3072,
        )

        # MIXED batch excludes decoding_reqs
        decode_req = _req(4096, output_len=10)
        prefill_req = _req(768)
        self.assertEqual(
            pit.compute_prefill_inflight_tokens(
                running_batch=_batch(
                    [prefill_req, decode_req],
                    forward_mode=MIXED_MODE,
                    decoding_reqs=[decode_req],
                )
            ),
            768,
        )

        # Pure DECODE batch reports 0 prefill tokens
        self.assertEqual(
            pit.compute_prefill_inflight_tokens(
                running_batch=_batch([decode_req], forward_mode=DECODE_MODE)
            ),
            0,
        )

        # convert_decode_to_extend (EXTEND + decoding_reqs) reports 0
        self.assertEqual(
            pit.compute_prefill_inflight_tokens(
                running_batch=_batch(
                    [decode_req],
                    forward_mode=EXTEND_MODE,
                    decoding_reqs=[decode_req],
                )
            ),
            0,
        )

        # Already-prefilled req (output_ids populated) or finished req reports 0
        completed_req = _req(1024, output_len=1)
        finished_req = _req(1024, finished=True)
        self.assertEqual(
            pit.compute_prefill_inflight_tokens(
                running_batch=_batch(
                    [completed_req, finished_req], forward_mode=EXTEND_MODE
                )
            ),
            0,
        )

    def test_cached_prefix_deduction_and_clamping(self):
        waiting = [
            # Matched via radix cache matcher
            _req(1000, num_matched_prefix_tokens=400),
            # Matched via prefix_len
            _req(800, prefix_len=300),
            # Both set: uses max without double-deducting
            _req(1000, num_matched_prefix_tokens=600, prefix_len=250),
            # Fully cached / clamped at 0
            _req(500, num_matched_prefix_tokens=500),
            _req(500, prefix_len=600),
            # Fallback to prefix_indices if prefix_len and num_matched are 0
            _req(400, prefix_indices=[0] * 120),
        ]
        self.assertEqual(
            pit.compute_prefill_inflight_tokens(waiting_queue=waiting),
            600 + 500 + 400 + 0 + 0 + 280,
        )

    def test_storage_prefetch_span_deduction(self):
        r_partial = _req(1000, num_matched_prefix_tokens=200, handle="h1")
        r_overlapping = _req(1000, num_matched_prefix_tokens=300, handle="h2")
        r_none = _req(500, num_matched_prefix_tokens=100, handle="h3")
        spans = {
            "h1": (200, 500),  # 300 storage tokens beyond cached prefix
            "h2": (100, 450),  # only [300, 450) = 150 tokens beyond cached prefix
            "h3": None,
        }
        total = pit.compute_prefill_inflight_tokens(
            waiting_queue=[r_partial, r_overlapping, r_none],
            get_waiting_storage_span=lambda h: spans.get(h),
        )
        # (1000 - 200 - 300) + (1000 - 300 - 150) + (500 - 100) = 500 + 550 + 400
        self.assertEqual(total, 1450)

    def test_combined_batches_chunked_launched_and_deduplication(self):
        # Chunked req (4096 total, 1024 already prefixed -> 3072 remaining)
        # Appears in BOTH chunked_reqs and running_batch -> counted ONCE!
        chunked = _req(4096, prefix_len=1024)
        # Launched overlap prefill req (2048 total, 512 cached -> 1536)
        # Appears in BOTH prefill_launched_reqs and running_batch -> counted ONCE!
        launched = _req(2048, num_matched_prefix_tokens=512)
        # Another active prefill req only in running_batch (1000 total, 200 cached -> 800)
        running_only = _req(1000, prefix_len=200)
        # Decode req in MIXED batch -> 0
        decoding = _req(3000, output_len=5)
        # Waiting queue reqs -> (1500 - 500) + 600 = 1600
        w1 = _req(1500, num_matched_prefix_tokens=500)
        w2 = _req(600)

        total = pit.compute_prefill_inflight_tokens(
            waiting_queue=[w1, w2],
            chunked_reqs=[chunked],
            prefill_launched_reqs=[launched],
            running_batch=_batch(
                [chunked, launched, running_only, decoding],
                forward_mode=MIXED_MODE,
                decoding_reqs=[decoding],
            ),
        )
        self.assertEqual(total, 3072 + 1536 + 800 + 1000 + 600)

    def test_disaggregated_prefill_and_decode_modes(self):
        waiting = [_req(1000, num_matched_prefix_tokens=200)]
        bootstrap = [_req(2000), _req(1500, num_matched_prefix_tokens=500)]
        active = _batch([_req(800, prefix_len=100)], forward_mode=EXTEND_MODE)

        # PD Prefill includes waiting + bootstrap + active prefill
        prefill_total = pit.compute_prefill_inflight_tokens(
            waiting_queue=waiting,
            bootstrap_reqs=bootstrap,
            running_batch=active,
            is_decode_disagg=False,
        )
        self.assertEqual(prefill_total, 800 + 2000 + 1000 + 700)

        # PD Decode always returns 0
        decode_total = pit.compute_prefill_inflight_tokens(
            waiting_queue=waiting,
            bootstrap_reqs=bootstrap,
            running_batch=active,
            is_decode_disagg=True,
        )
        self.assertEqual(decode_total, 0)

    def test_metrics_collector_and_reporter_wiring_contract(self):
        collector_src = (
            _REPO_ROOT
            / "python"
            / "sglang"
            / "srt"
            / "observability"
            / "metrics_collector.py"
        ).read_text(encoding="utf-8")
        reporter_src = (
            _REPO_ROOT
            / "python"
            / "sglang"
            / "srt"
            / "managers"
            / "scheduler_components"
            / "metrics_reporter.py"
        ).read_text(encoding="utf-8")

        # Valid syntax for both modified production files.
        ast.parse(collector_src)
        ast.parse(reporter_src)

        self.assertIn("num_prefill_inflight_tokens: int = 0", collector_src)
        self.assertIn('name="sglang:num_prefill_inflight_tokens"', collector_src)
        self.assertIn("stats.num_prefill_inflight_tokens", collector_src)
        self.assertIn("compute_prefill_inflight_tokens", reporter_src)
        self.assertIn("self.stats.num_prefill_inflight_tokens =", reporter_src)


if __name__ == "__main__":
    unittest.main()
