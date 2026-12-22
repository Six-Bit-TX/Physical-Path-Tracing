"""Small CPU-only behavioral checks for stress_run.py. No checkpoint required."""
import ctypes as C
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import psutil

import stress_run as driver


class MockGPU:
    """Echo poses for independent camera-replay checks, including intact views."""
    def __init__(self):
        self.cameras = [[] for _ in range(4)]

    def reset(self, diameter, speed, mode, y):
        self.mode, self.y, self.speed = mode, y, speed

    def step(self, addr):
        stats = (C.c_double*len(driver.STEP)).from_address(addr)
        self.y += self.speed/30
        stats[0] = self.y
        stats[1] = self.speed
        stats[2] += 1
        stats[-1] += 12

    def draw(self, cam, intact, rgb, bare, addr):
        if bool(bare) == bool(intact):
            raise AssertionError("Ball-free output pointer should be omitted only for intact views")
        self.cameras[3 if intact else self.mode].append(C.string_at(cam, 48))
        C.memset(rgb, 255, 3)
        if bare:
            C.memset(bare, 128, 3)
        (C.c_double*6).from_address(addr)[0] = 128

    def finish(self, addr):
        (C.c_uint64*4).from_address(addr)[0] = 2**64-1


class FakePeak:
    def __enter__(self):
        self.proc = psutil.Process()
        return self

    def __exit__(self, *args):
        pass

    def report(self):
        return dict(gpu="mock")


class CheckDriver(unittest.TestCase):
    def test_camera(self):
        pose = [1, 2, 3, 1, 8, 3, 90]
        np.testing.assert_allclose(driver.camera(pose),
            [1, 2, 3, 0, 1, 0, 1, 0, 0, 0, 0, 719/1279], rtol=1e-6)

    def test_record_and_replay(self):
        mock = MockGPU()
        with TemporaryDirectory() as tmpdir, patch.object(driver, "Peak", FakePeak):
            directory = Path(tmpdir)
            args = SimpleNamespace(frames=3, physics_only=False)
            data = driver.solve(mock, directory, directory, 16, 14, "ppt", args, {})
            self.assertEqual(data["ticks"], 12)
            self.assertEqual(data["digest"][0], "ffffffffffffffff")
            self.assertEqual(data["selected_poses"], 384)
            with patch.object(driver.stress_camera, "pose", side_effect=AssertionError):
                for tag in ("full", "eager"):
                    other = driver.solve(mock, directory, directory, 16, 14, tag, args, {})
                    self.assertEqual(data["poses_sha256"], other["poses_sha256"])
                    driver.compare(directory, data, other)
                driver.intact(mock, directory, directory)
            self.assertEqual(mock.cameras[0], mock.cameras[1])
            self.assertEqual(mock.cameras[0], mock.cameras[2])
            self.assertEqual(mock.cameras[3], mock.cameras[0][:1])
            self.assertEqual(json.loads((directory/"intact.json").read_text())["unique_views"], 1)
            with (directory/"full.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            self.assertEqual(float(rows[-1]["broken"]), 3)
            self.assertEqual(json.loads((directory/"paired.json").read_text())["frames"], 3)
            self.assertTrue((directory/"eager_paired.json").exists())
            # A transitory mismatch must fail even if the final hash matches.
            rows[1]["broken"] = "0.0"
            with (directory/"full.csv").open("w") as f:
                out = csv.DictWriter(f, fieldnames=driver.COLUMNS)
                out.writeheader()
                out.writerows(rows)
            with self.assertRaisesRegex(RuntimeError, "broken.*frame 1"):
                driver.compare(directory, data, json.loads((directory/"full.json").read_text()))
            for key in ("ppt", "full", "ppt_bare", "full_bare", "intact"):
                self.assertEqual((directory/(key+".rgb")).stat().st_size, 3*1280*720*3)


if __name__ == "__main__":
    unittest.main()
