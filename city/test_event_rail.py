"""Independent exact hard-sphere oracle for event_rail.cuh.

Run `python -m unittest test_event_rail` for CPU checks. Add EVENT_GPU=1 to
build a temporary CUDA test harness and check both GPU schedules directly.
"""
import ctypes as ct
from fractions import Fraction
from heapq import heappop, heappush
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

UNIT = 120_000  # position fixed point units per metre, 120 Hz
DIAMETER = 5 * UNIT
MASK = 2**32 - 1


def mix(x):
    x &= MASK
    x = (x ^ (x >> 16)) * 0x7feb352d & MASK
    x = (x ^ (x >> 15)) * 0x846ca68b & MASK
    return x ^ (x >> 16)


def initial(d, k, suppress):
    # World-space centres, rear to front. A speed of 1 mm/s advances one
    # position unit per tick.
    y = [0] * k
    y[-1] = -8 * UNIT
    for i in reversed(range(k - 1)):
        gap_mm = 35 + mix((d << 10) | i) % 111
        y[i] = y[i+1] - DIAMETER - 120 * gap_mm
    v = [2 + 18*i // (k-1) for i in range(k)]
    if d != suppress:
        v[0] = (3240 if d % 2 else 1480) + (0 if d < 2 else mix(d) % 240)
    return y, v


def reference(d, k, horizon, suppress=-1):
    """Continuous, local pair collisions with exact rational event times.

    Each centre follows y_i(t) = a_i + v_i*t until its next impact. The queue
    contains only approaching neighbors. Solve in physical coordinates, with
    no conversion to point particles and no assumed order of contacts.
    """
    a, v = initial(d, k, suppress)
    queue, contacts = [], []
    version = [0] * k

    def enqueue(i):
        if 0 <= i < k-1 and v[i] > v[i+1]:
            time = Fraction(a[i+1] - a[i] - DIAMETER, v[i] - v[i+1])
            heappush(queue, (time, i, version[i], version[i+1]))

    for i in range(k-1):
        enqueue(i)
    while queue and queue[0][0] <= horizon:
        time, i, vi, vj = heappop(queue)
        j = i + 1
        if vi != version[i] or vj != version[j]:
            continue
        # Equal masses exchange normal velocities at contact.
        x, y = a[i] + time*v[i], a[j] + time*v[j]
        assert y - x == DIAMETER
        v[i], v[j] = v[j], v[i]
        a[i], a[j] = x - time*v[i], y - time*v[j]
        version[i] += 1
        version[j] += 1
        contacts.append((time, j))
        for neighbor in (i-1, i, j):
            enqueue(neighbor)
    y = [int(p + horizon*u) for p, u in zip(a, v)]
    return contacts, y, v


def shot(contacts, y, v, horizon, query):
    """Arrival location rounded up in time to the first observable tick."""
    if contacts and contacts[-1][1] == len(y)-1:
        tick = math.ceil(contacts[-1][0])
        position = (y[-1] - (horizon - tick)*v[-1]) / UNIT
        speed = v[-1] / 1000
    elif query:
        # A query ending before the first street launch should produce no work.
        return (0, 0., 0., 0, 0)
    else:
        tick, position, speed = 0, 0., 0.
    digest = 0
    for time, j in contacts:
        digest ^= mix(j * 0x9e3779b9 + math.ceil(time))
    return tick, position, speed, len(contacts), digest


class Oracle(unittest.TestCase):
    def test_impulse_reaches_front(self):
        for k in (8, 128, 1024):
            for d in (0, 1, 17, 1023):
                with self.subTest(k=k, d=d):
                    _, initial_v = initial(d, k, -1)
                    contacts, y, v = reference(d, k, 10240)
                    self.assertEqual([j for _, j in contacts], list(range(1, k)))
                    self.assertEqual(v, sorted(initial_v))  # momentum and energy
                    self.assertTrue(all(b-a >= DIAMETER for a,b in zip(y,y[1:])))
                    ticks = [math.ceil(t) for t,_ in contacts]
                    self.assertTrue(all(a < b for a,b in zip(ticks,ticks[1:])))
                    self.assertLess(max(y[:-1]) + DIAMETER//2, 0)
                    self.assertLess(shot(contacts, y, v, 10240, False)[1], -2.5)

    def test_impulse_removed(self):
        contacts, y, v = reference(0, 128, 10240, 0)
        self.assertEqual(contacts, [])
        self.assertLess(y[-1] + DIAMETER//2, 0)
        self.assertEqual(v, initial(0, 128, 0)[1])


HARNESS = r"""
#include <cuda_runtime.h>
__host__ __device__ unsigned mix(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
#include "event_rail.cuh"

#define CHECK(call) do { auto e=(call); if(e!=cudaSuccess) return cudaGetErrorString(e); } while(0)
extern "C" const char* run(int n, int k, int deadline, int suppress, int query,
                          rail::Launch *out, rail::Ball *rods) {
    rail::Ball *b;
    rail::Launch *s;
    int *limit;
    CHECK(cudaMalloc(&b, n*k*sizeof(*b)));
    CHECK(cudaMalloc(&s, n*sizeof(*s)));
    CHECK(cudaMalloc(&limit, n*sizeof(int)));
    int limits[1024];
    for(int i=0;i<n;i++) limits[i]=deadline;
    CHECK(cudaMemcpy(limit,limits,n*sizeof(int),cudaMemcpyHostToDevice));
    rail::init<<<n,k>>>(b,s,suppress);
    CHECK(cudaGetLastError());
    if(query) rail::query<<<n,k>>>(b,s,limit);
    else for(int t=0;t<deadline;t+=4) rail::step<<<n,k>>>(b,s,t);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(out,s,n*sizeof(*s),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(rods,b,n*k*sizeof(*b),cudaMemcpyDeviceToHost));
    CHECK(cudaFree(limit));
    CHECK(cudaFree(s));
    CHECK(cudaFree(b));
    return nullptr;
}
"""


class Launch(ct.Structure):
    _fields_ = [('tick', ct.c_int), ('y', ct.c_float), ('speed', ct.c_float),
                ('contacts', ct.c_int), ('hash', ct.c_uint)]


class Ball(ct.Structure):
    _fields_ = [('q', ct.c_int), ('v', ct.c_int)]


@unittest.skipUnless(os.getenv('EVENT_GPU') == '1', 'set EVENT_GPU=1 for CUDA checks')
class CUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'rail.cu'
            source.write_text(HARNESS)
            target = source.with_suffix('.so')
            subprocess.run([os.getenv('NVCC', 'nvcc'), '-std=c++17', '-O3',
                            '-arch=' + os.getenv('CUDA_ARCH', 'sm_120'),
                            '-shared', '-Xcompiler=-fPIC', '-I'+str(Path(__file__).resolve().parent),
                            str(source), '-o', str(target)], check=True)
            cls.lib = ct.CDLL(str(target))
            cls.lib.run.restype = ct.c_char_p
            cls.lib.run.argtypes = [ct.c_int]*5 + [ct.POINTER(Launch), ct.POINTER(Ball)]

    def compare(self, k, horizon, query, suppress=-1, n=4):
        if not query:
            self.assertEqual(horizon % 4, 0)
        launches, balls = (Launch*n)(), (Ball*(n*k))()
        self.assertIsNone(self.lib.run(n, k, horizon, suppress, query, launches, balls))
        for d, actual in enumerate(launches):
            with self.subTest(d=d, k=k, ticks=horizon, query=query, suppress=suppress):
                events, y, v = reference(d, k, horizon, suppress)
                tick, location, speed, count, fingerprint = shot(events, y, v, horizon, query)
                self.assertEqual((actual.tick, actual.contacts, actual.hash), (tick, count, fingerprint))
                self.assertAlmostEqual(actual.y, location, delta=1e-6)
                self.assertAlmostEqual(actual.speed, speed, delta=5e-7)
                if query:
                    y, v = initial(d, k, suppress)
                if query or not tick:
                    # The query preserves input. Forward balls may be retired once
                    # their launch is committed, so check only the live ones.
                    observed = [(b.q-(k-1-i)*DIAMETER, b.v)
                                for i, b in enumerate(balls[d*k:(d+1)*k])]
                    self.assertEqual(observed, list(zip(y, v)))

    def test_deadline(self):
        for k in (8, 128, 1024):
            impact = math.ceil(reference(0, k, 10240)[0][-1][0])
            for end in (impact-1, impact, impact+1):
                self.compare(k, end, True)
            self.compare(k, (impact-1)//4*4, False)
            self.compare(k, (impact+3)//4*4, False)

    def test_all_sizes(self):
        for query in (True, False):
            for k in (8, 16, 32, 64, 128, 256, 512, 1024):
                self.compare(k, 7200, query)
            self.compare(128, 7200, query, suppress=0)
            self.compare(128, 7200, query, suppress=1)
            self.compare(8, 120, query, n=1024)


if __name__ == '__main__':
    unittest.main()
