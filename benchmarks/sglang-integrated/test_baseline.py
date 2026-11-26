import collections
import os
import tempfile
import unittest
from pathlib import Path

import baseline


class SuiteTests(unittest.TestCase):
    def archive(self):
        default = Path(__file__).resolve().parents[1] / "results-20261126/512-1024-c1-measure-r1"
        path = Path(os.environ.get("BASELINE_REPLAY",default))
        if not path.is_dir():
            self.skipTest("当前目录没有历史压测档案")
        return path

    def test_matrix(self):
        points = baseline.points()
        self.assertEqual(len(set(points)), 35)
        self.assertEqual(max(p.isl for p in points), 32768)
        self.assertEqual(max(p.isl+p.osl for p in points), 33792)
        self.assertEqual(len(points)*baseline.DEFAULT_REPEATS, 175)
        self.assertEqual(sum(p.count for p in points)*baseline.DEFAULT_REPEATS, 27300)
        self.assertEqual(collections.Counter(p.family for p in points),
                         {"prefill": 15, "decode": 15, "mixed": 5})
        for point in points:
            self.assertEqual(point.count, max(100, 5 * point.concurrency))
            for n in (point.warmup, point.count):
                order = baseline.recipe(point, n, seed=7)
                self.assertEqual(len(order), n)
                if point.family == "mixed":
                    for k in range(0, n, 4):
                        self.assertCountEqual(order[k:k+4], baseline.MIX)

    def test_exclusive_lock(self):
        with Path(__file__).open() as first, Path(__file__).open() as second:
            baseline.lock(first)
            with self.assertRaises(BlockingIOError):
                baseline.lock(second)

    def test_replay_real_round(self):
        p = self.archive()
        point = baseline.Point("decode", 512, 1024, 1)
        data = baseline.verify(p, point, 100)
        self.assertEqual(data["output_tokens"], 102400)
        self.assertEqual(data["requests"], 100)
        self.assertAlmostEqual(data["ttft_p95_ms"], data["official_ttft_p95_ms"], places=4)
        self.assertEqual(data["accept_length"], baseline.read(p/"official.jsonl")["accept_length"])
        with self.assertRaises(ValueError):
            baseline.verify(p, baseline.Point("mixed", 0, 0, 1), 100)

    def test_resume_only_committed_rounds(self):
        archive = self.archive()
        scratch = Path(__file__).parent / ".bench-checks"
        scratch.mkdir(exist_ok=True)
        point = baseline.Point("decode",512,1024,1)
        with tempfile.TemporaryDirectory(dir=scratch) as work:
            root = Path(work)
            slot = root / point.name / "r01"
            slot.mkdir(parents=True)
            (slot/"history").symlink_to(archive.resolve(),target_is_directory=True)
            self.assertEqual(baseline.pending(root,point,2),[1,2])
            receipt = baseline.verify(archive,point,100)
            baseline.save(slot/"verified.json",dict(attempt="history",**receipt))
            self.assertEqual(baseline.pending(root,point,2),[2])
            (slot/"history").unlink()
            self.assertEqual(baseline.pending(root,point,2),[1,2])

if __name__ == "__main__":
    unittest.main()
