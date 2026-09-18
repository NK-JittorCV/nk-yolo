#!/usr/bin/env python3
"""小规模 NMS 基准 — 实际检测后处理典型规模（数百到数千框）。"""

import time
import numpy as np
import jittor as jt

jt.flags.use_cuda = 1


def bench(n, iters=500):
    np.random.seed(42)
    dets = np.random.rand(n, 5).astype(np.float32)
    dets[:, :2] *= 100
    dets[:, 2:4] = dets[:, :2] + 5
    dets[:, 3] = 0.9
    x = jt.array(dets)

    for _ in range(50):
        jt.nms(x, 0.5)
    jt.sync_all()

    times = []
    for _ in range(iters):
        jt.sync_all()
        t0 = time.perf_counter()
        jt.nms(x, 0.5)
        jt.sync_all()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    return np.mean(times), np.std(times)


print(f"Jittor {jt.__version__} (bitmask + shared memory)")
for n in [64, 128, 256, 512, 1000, 2000, 5000]:
    mean, std = bench(n)
    print(f"n={n:>5}: {mean*1000:>8.2f}us ± {std*1000:.2f}us")
