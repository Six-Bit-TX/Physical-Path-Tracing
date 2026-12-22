"""Run with python -B -m unittest test_stress_score from city/."""
import csv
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
import stress_score as stress


class StressScoreTest(unittest.TestCase):
    def test_page_aligned_last_frame_and_mask_equivalence(self):
        # End each RGB array exactly at a mapping boundary and compare the
        # fast numerator against the original masked implementation on copies.
        rng = np.random.default_rng(123)
        src = rng.integers(0, 256, (5, 720, 1280, 3), dtype=np.uint8)
        src[2, :500] = src[4, :500]
        src[3, :600] = src[4, :600]
        with tempfile.TemporaryDirectory() as tmp:
            streams = []
            for name, img in zip(stress.STREAMS, src):
                path = Path(tmp) / name
                img.tofile(path)
                streams.append(np.memmap(path, dtype=np.uint8, mode="r", shape=img.shape))
            self.assertEqual(stress.measure(*streams), score.measure(*src))

    def test_order_masks_hashes_and_return(self):
        with tempfile.TemporaryDirectory() as tmp, patch("stress_score.HEIGHT", 2), \
                patch("stress_score.WIDTH", 4):
            folder = Path(tmp)
            out = folder / "grade"
            blank = np.zeros((1800, 2, 4, 3), dtype=np.uint8)
            a, b = blank.copy(), blank.copy()
            a[359:, 0, 0, 0] = b[359:, 0, 0, 0] = 60
            a[360, 0, 1, 1] = 3
            b[360, 1, 1, 1] = 4
            images = dict(ppt=blank, full=b, ppt_bare=a, full_bare=b, intact=blank)
            for name, stream in images.items():
                stream.tofile(folder / f"{name}.rgb")
            report = stress.score(out, folder, 1024, 25, video=False)
            self.assertEqual(report, json.loads((out / "scores.json").read_text()))
            self.assertTrue(report["passed"])
            self.assertEqual(report["min_exposed_return_px"], {"ppt_px": 0, "full_px": 1})
            self.assertEqual(report["diameter_m"], 1024)
            self.assertEqual(report["speed_mps"], 25)
            self.assertEqual(report["sha256"], {f"{k}.rgb": hashlib.sha256(v).hexdigest()
                                                for k, v in images.items()})
            self.assertEqual([s["frames"] for s in report["shots"]], [360, 720, 360, 360])
            self.assertEqual([s["damage_px"] for s in report["shots"]], [1, 722, 360, 360])
            self.assertEqual(report["total"]["damage_sse"], 25)
            self.assertAlmostEqual(report["shots"][1]["damage_psnr_db"],
                                   10*math.log10(722*3*255**2/25))
            with (out / "frames.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1800)
            self.assertEqual(rows[358]["damage_psnr_db"], "")
            self.assertEqual(rows[359]["damage_psnr_db"], "inf")
            self.assertEqual(rows[360]["shot"], "chase")
            self.assertEqual(rows[360]["damage_sse"], "25")
            self.assertEqual(rows[1439]["shot"], "elevated")
            self.assertEqual(rows[1440]["shot"], "return")
            a[-1] = 0
            a.tofile(folder / "ppt_bare.rgb")
            self.assertFalse(stress.score(out, folder, 1024, 25, video=False)["pass_return"])
            blank[:-1].tofile(folder / "intact.rgb")
            with self.assertRaisesRegex(ValueError, "intact.rgb"):
                stress.score(out, folder, 1024, 25, video=False)

    def test_reject_bad_shot_even_with_passing_average(self):
        black = np.zeros((1, 1, 3), np.uint8)
        gray = np.full_like(black, 20)
        ok = stress.measure(black, black, gray, gray, black)
        bad = stress.measure(black, gray, gray, gray, black)
        result = stress.summarize([ok]*1080 + [bad]*360 + [ok]*360, 16, 15)
        self.assertTrue(result["total"]["pass_rgb"])
        self.assertTrue(result["pass_return"])
        self.assertFalse(result["shots"][2]["pass_rgb"])
        self.assertFalse(result["passed"])
        with self.assertRaises(ValueError):
            stress.summarize([ok]*1799, 16, 15)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_encode_positions_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            red = np.zeros((4, 720, 1280, 3), np.uint8)
            red[..., 0] = 255
            red.tofile(p / "ppt.rgb")
            np.roll(red, 1, axis=3).tofile(p / "full.rgb")
            stress.encode(p, p, 1024, 45, frames=4)
            clip = str(p / "comparison.mp4")
            info, = json.loads(subprocess.check_output([
                "ffprobe", "-loglevel", "error", "-show_streams", "-of", "json", clip]))["streams"]
            self.assertEqual(info["codec_name"], "h264")
            self.assertEqual(info["avg_frame_rate"], "30/1")
            self.assertEqual(int(info["nb_frames"]), 4)
            self.assertEqual((info["width"], info["height"]), (2568, 872))
            data = subprocess.check_output([
                "ffmpeg", "-loglevel", "error", "-i", clip, "-frames:v", "1",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
            frame = np.frombuffer(data, np.uint8).reshape(872, 2568, 3)
            np.testing.assert_allclose(frame[400, 640], [255, 0, 0], atol=5)
            np.testing.assert_allclose(frame[400, -640], [0, 255, 0], atol=5)


if __name__ == "__main__":
    unittest.main()
