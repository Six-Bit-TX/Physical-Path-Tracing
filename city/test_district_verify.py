"""CPU-only checks of the district report audit with synthetic evidence."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import district_score
import district_verify as audit


class DistrictAuditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_inventory_rejects_overlapping_crops(self):
        entries = [dict(id=i, offset=200000*i, sites=200000, x=64*i, y=0)
                   for i in range(1024)]
        data = dict(count=1024, sites=1024*200000, districts=entries,
                    source="MatrixCity big_city/full30", source_sites=1_440_672_488,
                    crop_m=[[0, 64], [0, 64], [-8, 48]])
        path = self.root / "data.json"
        path.write_text(json.dumps(data))
        self.assertEqual(audit.inventory(path)[16], 16*200000)
        entries[100]["x"] -= 8
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "overlapping crop"):
            audit.inventory(path)

    def test_weak_pair_and_replay(self):
        offsets = [200000*i for i in range(65)]
        poses, rows = [], []
        for i in range(1800):
            y = 5+i/100
            eye = -5 if i < 360 or i >= 1440 else y-8 if i < 1080 else 1
            poses.append([26.6, eye, 3.11, 26.6, eye+8, 3.11, 60])
            rows.append(dict(frame=i, ms=7, physics_ms=3, render_ms=4,
                             y=y, angle=(y-5)/2.5, speed=.30, local_broken=2, local_direct=1,
                             local_moving=1, grain_contacts=i, ball_contacts=0,
                             weak_arrivals=max(0, i-239), incoming_y=0, incoming_speed=0,
                             incoming_angle=0, total_ball_contacts=0))
        runs = []
        for tag, source, active in [("ppt", "live", 8), ("full", "replay", 64)]:
            for i, r in enumerate(rows):
                r.update(active_districts=active, broken=2*active, direct=active, moving=active,
                         total_grain_contacts=i*active)
            meta = dict(solver=tag, scenario="weak", districts=64, simulated_districts=active,
                        particles=offsets[-1], simulated_particles=offsets[active], hz=120,
                        frames=1800, ticks=7200, width=1280, height=720, poses_source=source,
                        poses_sha256="c"*64, binary_sha256="a"*64, ptx_sha256="b"*64,
                        digest="d"*16, peak_vram_bytes=1024, seconds=12.6, fps=1800/12.6,
                        physics_s=5.4, render_s=7.2, p95_ms=7, worst_ms=7, late_frames=0,
                        local_broken=2, broken=2*active, ball_contacts=0, weak_arrivals=1560)
            (self.root / f"{tag}.json").write_text(json.dumps(meta))
            with (self.root / f"{tag}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            runs.append(audit.timings(self.root, tag, "weak", 64, offsets, "c"*64))
            final = dict(y=y, speed=.30, angle=(y-5)/2.5, broken=2, direct=1, moving=1,
                         grain_contacts=1799, weak_arrivals=1560, ball_contacts=0, first_break_tick=0)
            with (self.root / f"{tag}_districts.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["district", "digest", *final])
                writer.writeheader()
                for i in range(active):
                    writer.writerow(dict(district=i, digest="d"*16, **final))
            audit.districts(self.root, runs[-1], offsets)
        audit.paired(*runs)
        audit.cameras(poses, runs[0][1])
        runs[1][1][500]["speed"] += 0.001
        with self.assertRaisesRegex(ValueError, "speed differs at frame 500"):
            audit.paired(*runs)
        poses[-1][1] += 1
        with self.assertRaisesRegex(ValueError, "fixed view drift"):
            audit.cameras(poses, runs[0][1])
        runs[1][1][-1]["broken"] += 1
        with self.assertRaisesRegex(ValueError, "total broken"):
            audit.districts(self.root, runs[1], offsets)

    @patch.multiple("stress_score", WIDTH=8, HEIGHT=4)
    @patch.multiple("stress_verify", W=8, H=4)
    @patch.multiple("district_verify", W=8, H=4)
    def test_raw_pair_and_corrupt_frame(self):
        # A visible change with the ball in a different pixel. One byte of
        # discrepancy exercises pooled finite RGB PSNR as well as exact damage.
        image = np.zeros((1800, 4, 8, 3), dtype=np.uint8)
        image.tofile(self.root / "intact.rgb")
        image[:, 0, 0, 0] = 64
        for tag in ("ppt", "full"):
            image.tofile(self.root / f"{tag}_bare.rgb")
        image[:, 0, 1, 0] = 255
        image.tofile(self.root / "ppt.rgb")
        image[0, 0, 1, 0] -= 1
        image.tofile(self.root / "full.rgb")
        district_score.score(self.root, self.root, "strong", 4, threads=2)
        audit.scores(self.root, "strong", 4, self.root)

        path = self.root / "frames.csv"
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        rows[0]["rgb_sse"] = "2"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "psnr_db"):
            audit.scores(self.root, "strong", 4)


if __name__ == "__main__":
    unittest.main()
