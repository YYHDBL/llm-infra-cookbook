import unittest

from prefill_gap import occupied, split_gap


class GapTest(unittest.TestCase):
    def test_all_streams_and_nested_calls_count_once(self):
        gpu = [(2, 4), (3, 5), (8, 9)]
        host = [(0, 10, "run_batch"), (4, 6, "stream_sync"), (6, 8, "event_sync")]
        self.assertEqual(occupied(0, 10, gpu), 4)
        spans = split_gap(0, 10, gpu, host)
        self.assertEqual(spans, [(0, 2, "run_batch"), (5, 6, "stream_sync"),
                                 (6, 8, "event_sync"), (9, 10, "run_batch")])


if __name__ == "__main__":
    unittest.main()
