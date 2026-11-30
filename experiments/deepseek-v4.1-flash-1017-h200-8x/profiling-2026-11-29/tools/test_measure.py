import unittest

from measure import stream_statistics


class StreamStatisticsTest(unittest.TestCase):
    def test_preserves_wait_between_multi_token_flushes(self):
        events = [[0.125, 1], [0.375, 3], [0.4375, 4]]
        raw, per_token = stream_statistics(events)
        self.assertEqual(raw, [0.25, 0.0625])
        self.assertEqual(per_token, [0.125, 0.125, 0.0625])
