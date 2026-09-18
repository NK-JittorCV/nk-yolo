#!/usr/bin/env python3
"""torchvision NMS 基准 — 与 Jittor 各版本对比（相同数据、相同计时方式）。"""

import time
import numpy as np
import torch
import torchvision.ops as tv_ops


def bench(n, iters=100):
    np.random.seed(42)
    dets = np.random.rand(n, 5).astype(np.float32)
    dets[:, :2] *= 100
    dets[:, 2:4] = dets[:, :2] + 5
    dets[:, 3] = 0.9

    boxes = torch.from_numpy(dets[:, :4]).cuda()
    scores = torch.from_numpy(dets[:, 3]).cuda()

    # warmup
    for _ in range(10):
        tv_ops.nms(boxes, scores, 0.5)
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tv_ops.nms(boxes, scores, 0.5)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    return np.mean(times), np.std(times)


print(f"torchvision {tv_ops.__name__} / PyTorch {torch.__version__}")
for n in [10000, 20000, 50000]:
    mean, std = bench(n)
    print(f"n={n:>6}: {mean:.3f}ms ± {std:.3f}ms")
