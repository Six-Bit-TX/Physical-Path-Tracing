"""Run with python3 -B -m unittest test_score from city/."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import score


class ScoreTest(unittest.TestCase):
    def test_union_rgb_and_empty(self):
        image = np.zeros((1, 4, 3), np.uint8)
        blank = score.measure(image, image, image, image, image)
        self.assertIsNone(score.psnr(blank["damage_sse"], blank["damage_px"]))
        self.assertEqual(score.psnr(blank["rgb_sse"], blank["pixels"]), "inf")
        # The ball obscures all damage in the main stream. One changed
        # pixel is shared. Other pixels changed in only one of the solves.
        ppt, full = image.copy(), image.copy()
        ppt[0, 0, 2] = 1
        ppt[0, 1, 0] = 255
        full[0, 1, 0] = 250
        full[0, 2, 1] = 16
        r = score.measure(image, image, ppt, full, image)
        self.assertEqual(r["ppt_changed_px"], 2)
        self.assertEqual(r["full_changed_px"], 2)
        self.assertEqual(r["damage_px"], 3)
        self.assertEqual(r["ppt_damage_energy"], 1 + 255**2)
        self.assertEqual(r["full_damage_energy"], 250**2 + 16**2)
        self.assertEqual(r["rgb_sse"], 0)
        self.assertEqual(r["damage_sse"], 1 + 5**2 + 16**2)
        self.assertAlmostEqual(score.psnr(r["damage_sse"], 3),
                               -10*math.log10((1+25+256)/(9*255**2)))

    def test_pool_weight_by_pixel_count(self):
        black = np.zeros((1, 4, 3), np.uint8)
        white = np.full_like(black, 255)
        spot = black.copy()
        spot[0, 0, :] = 255
        rows = [score.measure(white, black, white, black, black),
                score.measure(black, black, spot, spot, black)]
        shot = score.pool("test", 10, rows)
        self.assertEqual(shot["end_frame_exclusive"], 12)
        self.assertAlmostEqual(shot["psnr_db"], 10*math.log10(2))
        self.assertAlmostEqual(shot["damage_psnr_db"], 10*math.log10(5/4))
        self.assertFalse(shot["pass_rgb"])

    def test_failure_even_if_overall_good(self):
        black = np.zeros((1, 1, 3), np.uint8)
        gray = np.full_like(black, 20)
        ok = score.measure(black, black, gray, gray, black)
        failed = score.measure(black, gray, gray, gray, black)
        report = score.summarize([ok]*180 + [failed]*60 + [ok]*60, 4)
        self.assertTrue(report["total"]["pass_rgb"])
        self.assertFalse(report["passed"])
        self.assertFalse(report["shots"][2]["pass_rgb"])
        self.assertTrue(report["pass_return"])
        with patch("score.psnr", return_value=25.0):
            self.assertFalse(score.pool("test", 0, [ok])["pass_rgb"])

    def test_streams_and_return_guard(self):
        with tempfile.TemporaryDirectory() as tmp, patch("score.HEIGHT", 2), patch("score.WIDTH", 3):
            folder = Path(tmp)
            blank = np.zeros((300, 2, 3, 3), dtype=np.uint8)
            altered = blank.copy()
            altered[45:, 0, 0, 2] = 80
            for stream in score.STREAMS:
                (blank if stream == "intact" else altered).tofile(folder / (stream + ".rgb"))
            report = score.score(folder, folder, 4, video=False)
            self.assertEqual(report, json.loads((folder / "scores.json").read_text()))
            self.assertTrue(report["passed"])
            self.assertEqual(report["diameter_m"], 4)
            self.assertEqual(report["sha256"]["ppt.rgb"], hashlib.sha256(altered).hexdigest())
            self.assertEqual([s["frames"] for s in report["shots"]], [90, 90, 60, 60])
            self.assertEqual(report["total"]["damage_px"], 255)
            for name, expected in [("frames.csv", 301), ("scores.csv", 5)]:
                self.assertEqual(len((folder / name).read_text().splitlines()), expected)
            altered[299] = 0
            altered.tofile(folder / "ppt_bare.rgb")
            self.assertFalse(score.score(folder, folder, 4, video=False)["pass_return"])
            blank[:-1].tofile(folder / "intact.rgb")
            with self.assertRaisesRegex(ValueError, "intact.rgb"):
                score.score(folder, folder, 4, video=False)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg")
    def test_comparison(self):
        red = np.zeros((720, 1280, 3), np.uint8)
        red[..., 0] = 255
        green = np.roll(red, 1, axis=2)
        board = score.Comparison(4)
        pixels = board.compose(0, 0, red, green)
        np.testing.assert_array_equal(pixels[board.header:-board.footer, :1280], red)
        np.testing.assert_array_equal(pixels[board.header:-board.footer, -1280:], green)
        with tempfile.TemporaryDirectory() as tmp:
            with score.encoder(Path(tmp), 4) as write:
                for i in range(4):
                    write(i, 0, red, green)
            info = json.loads(subprocess.check_output([
                "ffprobe", "-loglevel", "error", "-show_streams", "-of", "json",
                f"{tmp}/comparison.mp4"]))["streams"][0]
            self.assertEqual(info["codec_name"], "h264")
            self.assertEqual(info["avg_frame_rate"], "30/1")
            self.assertEqual(int(info["nb_frames"]), 4)
            self.assertEqual((info["width"], info["height"]), (board.width, board.height))


if __name__ == "__main__":
    unittest.main()
