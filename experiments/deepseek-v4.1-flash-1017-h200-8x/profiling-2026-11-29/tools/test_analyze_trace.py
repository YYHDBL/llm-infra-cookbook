import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import analyze_trace


def event(category, name, start, duration, stream=100, pid=0):
    return dict(ph="X", cat=category, name=name, ts=start, dur=duration, tid=stream, pid=pid)


class TraceTest(unittest.TestCase):
    def test_matches_a_prefill_insertion_to_an_already_streaming_request(self):
        rank = dict(origin_unix_s=10, steps=[
            dict(stage="decode", end_us=0),
            dict(stage="prefill", run_batch_start_us=10000, end_us=90000),
            dict(stage="decode", run_batch_start_us=100000),
        ], decode_transitions=[dict(prefill_steps=1, previous_step=0, current_step=2)])
        stream = dict(input_tokens=512, send_unix=9, events=[[.3, 1], [1.005, 2], [1.11, 5], [1.12, 6]])
        matched = analyze_trace.align_sse(rank, [stream])[0]["by_input_tokens"]["512"]
        self.assertEqual(matched["requests"], 1)
        self.assertAlmostEqual(matched["median_event_gap_ms"], 105)
        self.assertAlmostEqual(matched["median_token_gap_ms"], 35)

    def test_step_budget_preserves_overlap_and_unknown_work(self):
        events = [
            event("gpu_user_annotation", "scheduler.run_batch", 10, 20),
            event("gpu_user_annotation", "step[EXTEND bs=1 toks=8192]", 10, 20),
            event("gpu_user_annotation", "scheduler.run_batch", 35, 25),
            event("gpu_user_annotation", "step[DRAFT bs=8]", 35, 5),
            event("gpu_user_annotation", "step[VERIFY bs=8]", 40, 20),
            event("kernel", "some_draft_projection", 35, 5),
            event("kernel", "flash_fwd_splitkv_mla_fp8_sparse_kernel", 40, 8),
            event("kernel", "ncclDevKernel_AllReduce", 44, 7, stream=99),
            event("kernel", "deep_gemm::sm90_fp8_gemm_1d2d_impl", 51, 5),
            event("kernel", "unclassified", 56, 3),
            event("gpu_memcpy", "Memcpy HtoD", 31, 2, stream=99),
            event("user_annotation", "scheduler.get_next_batch_to_run", 30, 4, stream=42, pid=442),
        ]
        work = Path(__file__).parent / ".work"
        work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            trace = Path(tmp) / "capture-TP-0-EP-0.trace.json.gz"
            output = Path(tmp) / "stats.json"
            with gzip.open(trace, "wt") as stream:
                json.dump({"traceEvents": events}, stream)
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("analyze_trace.py")), str(trace), "--output", str(output)],
                text=True, capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            stats = json.loads(output.read_text())
        step = stats["ranks"]["0"]["steps"][1]
        self.assertEqual(step["stage"], "decode")
        self.assertEqual(step["actual_batch_size"], 8)
        self.assertEqual(step["duration_us"], 30)
        self.assertEqual(step["draft_span_us"], 5)
        self.assertEqual(step["target_verify_span_us"], 20)
        self.assertEqual(step["gpu_overlap_us"], 4)
        self.assertEqual(step["pre_batch_gpu_gap_us"], 3)
        self.assertEqual(step["run_batch_gpu_gap_us"], 1)
        self.assertEqual(step["gap_during_host_scheduler_us"], 2)
        self.assertEqual(step["exclusive_us"], dict(attention=4, moe_gemm=5, collective=7,
                                                    dspark=5, gpu_gap=4, other_gpu=5))
        self.assertEqual(stats["ranks"]["0"]["kernel_inclusive_us"]["decode"]["attention"], 8)


if __name__ == "__main__":
    unittest.main()
