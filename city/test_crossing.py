"""CPU-only checks for the launch log, swept contacts and lazy scheduling."""
import unittest
import numpy as np

from crossing import Junction, N, R, Segment, body_probe, impact, collide


class Events(unittest.TestCase):
    def test_no_camera(self):
        h = body_probe(0, True)
        self.assertEqual([e["event"] for e in h["trace"]], ["query", "BC", "AB"])
        first, prior, hit = h["trace"]
        self.assertEqual(first["root"], "body")
        self.assertEqual(first["at"], 17.2)
        self.assertEqual(prior["at"], 10)
        self.assertEqual(prior["resolved_at"], first["at"])
        self.assertAlmostEqual(hit["at"], 20.6)
        self.assertEqual(h["b_ticks"] + h["c_ticks"] + h["render_samples"], 0)
        for delay, c in ((0, False), (6, True), (6, False)):
            self.assertFalse(any(e["event"] == "AB" for e in body_probe(delay,c)["trace"]))

    def test_camera_replay(self):
        for delay, count in [(0, 340), (6, 160)]:
            ppt, full = Junction(delay, True), Junction(delay, False)
            for i in range(N):
                p, f = ppt.frame(i), full.frame(i)
                if p is None:
                    self.assertTrue(f is None or f.y < -R)
                else:
                    np.testing.assert_allclose([p.x, p.y], [f.x, f.y], rtol=0, atol=1e-8)
            self.assertEqual(ppt.queries, 1)
            self.assertEqual(ppt.samples, count)
            self.assertEqual((ppt.b_ticks, ppt.c_ticks), (0,0))
            self.assertEqual(full.b_ticks, 3600-delay*120)
            self.assertEqual(full.c_ticks, 3000-delay*120)

    def test_continuous_contact(self):
        a = Segment(0, 0, 0, 1, 0)
        b = Segment(0, 10.5, 0, -1, 0)
        self.assertIsNone(impact(a, b, 0, 2.7))
        t = impact(a, b, 2.7, 2.8)
        self.assertAlmostEqual(t, 2.75)
        left, right = collide(a, b, t)
        self.assertEqual((left.vx, right.vx), (-1, 1))
        self.assertIsNone(impact(left, right, t, 3.0))
