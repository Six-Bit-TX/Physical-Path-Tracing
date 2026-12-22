"""CPU invariants for the district scheduler and paired timing summary."""
import unittest

from district_run import DELAY, SCENARIOS, SIZES, dependencies
from district_repeat import summarize


class Scheduler(unittest.TestCase):
    def test_deadline(self):
        # A pulse written at tick zero first reaches the next district on
        # zero-based tick 960, i.e., only if tick 961 is included.
        for s in SCENARIOS:
            self.assertEqual(dependencies(s, 1), {0: 0})
            for n in SIZES:
                for duration in (1, DELAY, DELAY+1, 2*DELAY, 7200, 1024*DELAY):
                    actual = dependencies(s, n, duration)
                    if s == "independent":
                        self.assertEqual(actual, {0: 0})
                        continue
                    span = 1 if s == "weak" else 2
                    expected = {i: i//span*DELAY for i in range(n) if i//span*DELAY < duration}
                    self.assertEqual(actual, expected)

    def test_cut_has_no_early_path(self):
        for s in ("strong", "weak"):
            active = dependencies(s, 1024)
            last = max(active)
            self.assertGreaterEqual(active[last]+DELAY, 7200)
            if s == "strong":
                self.assertTrue(all((i^1) in active for i in active))

    def test_paired_order(self):
        records = [dict(scenario="weak", districts=1024, repeat=i, solver=k, seconds=v, setup_s=1)
                   for i,(p,f) in enumerate([(1,2), (100,200), (2,60)])
                   for k,v in (("ppt",p), ("full",f))]
        summary, = summarize(records[::-1])
        self.assertEqual(summary["speedup_median"], 2)
        self.assertEqual(summary["speedup_max"], 30)
        self.assertEqual(summary["ppt_median_s"], 2)
        self.assertEqual(summary["full_median_s"], 60)


if __name__ == "__main__":
    unittest.main()
