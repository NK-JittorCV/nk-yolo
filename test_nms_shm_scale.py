#!/usr/bin/env python3
"""扩展性基准：不同 n 和 box 宽度下的共享内存 NMS 提升。"""

import time
import numpy as np
import jittor as jt

jt.flags.use_cuda = 1


def bench(n, box_elems, iters=100):
    np.random.seed(42)
    # box: [x1,y1,x2,y2,score, 额外特征...]
    dets = np.random.rand(n, 4 + box_elems).astype(np.float32)
    dets[:, :2] *= 100
    dets[:, 2:4] = dets[:, :2] + 5
    dets[:, 3] = 0.9  # score
    x = jt.array(dets)

    # warmup
    for _ in range(10):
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


for n in [20000, 50000]:
    mean, std = bench(n, 5)
    print(f"n={n:>6}, box=5: {mean:.3f}ms ± {std:.3f}ms")
