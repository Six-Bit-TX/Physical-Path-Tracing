"""CPU-only regression tests. Run python -B -m unittest test_district_score in city/."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import district_score


class DistrictScoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name)
        self.out = self.raw / "reports"
        for attr, value in [("HEIGHT", 2), ("WIDTH", 4)]:
            p = patch("stress_score." + attr, value)
            p.start()
            self.addCleanup(p.stop)
        intact = np.zeros((1800, 2, 4, 3), np.uint8)
        bare = intact.copy()
        bare[359:, 0, 0, 0] = 8
        bare[359:, 1, 0, 0] = 7
        self.images = dict(ppt=bare.copy(), full=bare.copy(), ppt_bare=bare,
                           full_bare=bare, intact=intact)
        for key, image in self.images.items():
            image.tofile(self.raw / f"{key}.rgb")

    def test_raw_reports_and_visibility(self):
        self.images["full"][-1, 0, 0, 1] = 1  # sphere covers the exposed pixel
        self.images["full"].tofile(self.raw / "full.rgb")
        report = district_score.score(self.out, self.raw, "weak", 64)
        self.assertEqual(report, json.loads((self.out / "scores.json").read_text()))
        self.assertEqual(report["scenario"], "weak")
        self.assertEqual(report["districts"], 64)
        self.assertEqual(report["reference"], "indexed")
        self.assertNotIn("diameter_m", report)
        self.assertTrue(report["passed"])
        self.assertEqual([s["frames"] for s in report["shots"]], [360, 720, 360, 360])
        self.assertEqual(report["total"]["rgb_sse"], 1)
        self.assertEqual(report["total"]["damage_psnr_db"], "inf")
        self.assertEqual(report["min_exposed_return_px"], {"ppt_px": 1, "full_px": 0})
        self.assertEqual(report["sha256"], {f"{k}.rgb": hashlib.sha256(v).hexdigest()
                                            for k, v in self.images.items()})
        with (self.out / "visibility.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 360)
        self.assertEqual(rows[-1], dict(frame="1799", ppt_px="1", full_px="0"))
        self.assertFalse((self.out / "comparison.mp4").exists())

    def test_failed_shot_and_incomplete_input(self):
        self.images["full"][1080:1440] += 20
        self.images["full"].tofile(self.raw / "full.rgb")
        report = district_score.score(self.out, self.raw, "strong", 1024, video=False)
        self.assertTrue(report["total"]["pass_rgb"])
        self.assertFalse(report["shots"][2]["pass_rgb"])
        self.assertFalse(report["passed"])
        self.images["intact"][:-1].tofile(self.raw / "intact.rgb")
        with self.assertRaisesRegex(ValueError, "intact.rgb"):
            district_score.score(self.out, self.raw, "independent", 1)

    @patch("stress_score.encode_streams")
    @patch("district_score.VideoLabels")
    def test_large_case_video(self, labels, encode):
        district_score.score(self.out, self.raw, "independent", 1024)
        self.assertIn("Independent activity", labels.call_args.args[0])
        self.assertEqual(labels.call_args.args[1], "Indexed simulation")
        encode.assert_called_once_with(self.out, self.raw, labels.return_value)


if __name__ == "__main__":
    unittest.main()
