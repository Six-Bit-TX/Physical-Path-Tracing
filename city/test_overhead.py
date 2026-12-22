"""Small CPU checks for overhead camera geometry, deadlines and quality."""
import io
import unittest

import numpy as np

from overhead_cameras import check_plan
from overhead_movie import read_array
from overhead_predict import summarize
from overhead_report import psnr


class Overhead(unittest.TestCase):
    def test_half_open_vertical_boundary(self):
        roads=np.array([[-3152,4736,0],[-3088,4736,0]])
        counts,end,_=check_plan(np.array([[0,0,32,64],[31,63,2,2],[32,0,32,64]]),roads)
        self.assertEqual(counts.tolist(),[1,2,1])
        self.assertEqual(end.tolist(),[8,12])

    def test_transpose(self):
        counts,end,_=check_plan(np.array([[63,31,1,1],[64,31,1,1],[63,32,1,1]]),
                                np.array([[-3152,4800,1]]))
        self.assertEqual(counts.tolist(),[1,0,0])
        self.assertEqual(end.tolist(),[4])

    def test_delayed_pressure(self):
        roads=np.array([[-3152+i*64,4736,0] for i in range(4)])
        _,end,drivers=check_plan(np.tile([32,0,32,64],(481,1)),roads)
        self.assertEqual(end.tolist(),[0,1924,0,0])
        self.assertEqual(drivers.tolist(),[964,1924,964,4])

    def test_revisit_uses_last_deadline(self):
        roads=np.array([[-3152,4736,0],[-3088,4736,0]])
        _,end,_=check_plan(np.array([[0,0,32,64],[32,0,32,64],[0,0,32,64]]),roads)
        self.assertEqual(end.tolist(),[12,8])

    def test_psnr_regions(self):
        self.assertAlmostEqual(psnr(255**2*3,1),0)
        self.assertAlmostEqual(psnr(255**2*3,1000),30)
        self.assertTrue(np.isinf(psnr(0,100)))

    def test_late_cut_and_outlier(self):
        costs=np.ones((3,2560))
        costs[:,2304]=[20,30,40]
        v=summarize(costs)
        self.assertEqual(v["worst_ms"],40)
        self.assertEqual(v["cut_ms"],30)
        self.assertEqual(v["over_33ms"],1)
        self.assertEqual(v["worst_tick"],9220)
        self.assertRaises(ValueError,summarize,costs[:,:-1])

    def test_sparse_rgb_words(self):
        words=np.array([0x00FF1234,0x00445566],dtype="<u4")
        np.testing.assert_array_equal(read_array(io.BytesIO(words.tobytes()),"<u4",2),words)
        self.assertRaises(EOFError,read_array,io.BytesIO(words.tobytes()),"<u4",3)
