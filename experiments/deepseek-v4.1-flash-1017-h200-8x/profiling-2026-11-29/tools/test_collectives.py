import unittest

from collectives import Split, split_collective


class CollectiveSplitTests(unittest.TestCase):
    def test_arrival_split_uses_last_finish(self):
        split = split_collective([(0, 104), (100, 108), (7, 105)])
        self.assertEqual(split, Split(arrival_ns=100, after_arrival_ns=8, span_ns=108,
                                      longest_kernel_ns=104, finish_skew_ns=4))

    def test_disjoint_intervals_are_not_a_valid_ordinal_match(self):
        with self.assertRaises(ValueError):
            split_collective([(0, 5), (7, 10)])
