"""CPU-only checks of the event evidence audit, including corrupted reports."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import event_rgb
import event_verify as audit


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class EventAudit(unittest.TestCase):
    def setUp(self):
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.root = Path(storage.name)

    def test_deadlines(self):
        self.assertEqual(audit.budget("regional", 1024, 960), (2, 1920))
        self.assertEqual(audit.budget("event", 1024, 964), (4, 1936))
        self.assertEqual(audit.budget("event", 1024, 10240), (22, 119680))
        self.assertEqual(audit.budget("event", 1, 7200), (1, 7200))

    def test_trajectory_prefixes(self):
        path = self.root/"observed.csv"
        rows = [dict(tick=4, y=1.2, speed=1, angle=0, local_broken=0, moving=0, grain=0,
                     encounters=0, arrivals=0, visitor_y=10, visitor_speed=-0., visitor_angle=-0.)]
        rows.append(dict(rows[0], tick=8, y=1.23, local_broken=2))
        save(path, rows)
        states = np.array([list(row.values())[1:] for row in rows], dtype="<f4").astype("<f8")
        endpoints = {r["tick"]: dict(r, timeline=sha256(states[:i+1].tobytes()).hexdigest())
                     for i, r in enumerate(rows)}
        audit.trajectory(path, endpoints)
        endpoints[4]["timeline"] = "f"*64
        with self.assertRaisesRegex(ValueError, "mismatch at 4"):
            audit.trajectory(path, endpoints)

    @patch("event_verify.inventory", return_value=[209601*i for i in range(17)])
    def test_sweep(self, _inventory):
        meta = dict(cases=[[16, 128, 7200]], solvers=sorted(audit.SOLVERS), repeats=1,
                    hz=120, gpu="synthetic", binary_sha256="f"*64, ptx_sha256="e"*64)
        rows = []
        for tag in meta["solvers"]:
            launched = 15 if tag == "event" else 16
            row = dict(solver=tag, districts=16, particles=16*209601, k=128, balls=2048, ticks=7200,
                       repeat=0, resident=16, planned_ticks=61440 if tag == "event" else 115200,
                       setup_s=0.1, physics_s=2, fps=900, launch_tick=971, visitor_tick=418,
                       chain_contacts=127, chain_hash="431f5900", visitor_hash="bd5d374c",
                       launched=launched, rail_contacts=127*launched, grain_total=8, encounters_total=1,
                       local_broken=6, broken=40, grain=8, encounters=1, arrivals=150,
                       digest="a"*16, timeline="b"*64)
            rows.append(row)

        def check():
            save(self.root/"measurements.csv", rows)
            return audit.measurements(self.root, meta, True)

        self.assertEqual(check(), 6)
        for field, value, reason in (("timeline", "d"*64, "timeline"), ("chain_hash", "0"*8, "contact"),
                                     ("visitor_tick", 419, "contact"), ("fps", 901, "FPS"),
                                     ("planned_ticks", 7200, "deadlines"), ("balls", 1000, "ball count"),
                                     ("rail_contacts", 127, "contact")):
            with self.subTest(field=field), patch.dict(rows[-1], {field: value}):
                with self.assertRaisesRegex(ValueError, reason):
                    check()

    @patch.multiple("event_verify", W=8, H=4)
    @patch.multiple("event_rgb", WIDTH=8, HEIGHT=4)
    @patch("event_rgb._sheet")
    def test_rgb(self, _sheet):
        full = np.zeros((4, 8, 3), dtype=np.uint8)
        offset = full.copy()
        offset[0, 0, 0] = 3
        recorder = event_rgb.RGB(self.root)
        for view in audit.VIEWS:
            recorder.add(4, view, full, full, full, full)
            recorder.add(10240, view, full, full, offset, full+100)
        recorder.finish()
        self.assertEqual(audit.visuals(self.root, [4, 10240], False), 4)
        path = self.root/"scores.json"
        scores = json.loads(path.read_text())
        scores["total"]["event"]["psnr_db"] += 0.1
        path.write_text(json.dumps(scores))
        with self.assertRaisesRegex(ValueError, "pooled"):
            audit.visuals(self.root, [4, 10240], False)
        with (self.root/"frames.csv").open() as f:
            rows = list(csv.DictReader(f))
        rows[1]["full_sha256"] = "b"*64
        save(self.root/"frames.csv", rows)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            audit.visuals(self.root, [4, 10240], False)


if __name__ == "__main__":
    unittest.main()
