#!/usr/bin/env python3
"""torchvision NMS 小规模基准 — 与 Jittor 相同数据相同计时方式。"""

import time
import numpy as np
import torch
import torchvision.ops as tv_ops


def bench(n, iters=500):
    np.random.seed(42)
    dets = np.random.rand(n, 5).astype(np.float32)
    dets[:, :2] *= 100
    dets[:, 2:4] = dets[:, :2] + 5
    dets[:, 3] = 0.9

    boxes = torch.from_numpy(dets[:, :4]).cuda()
    scores = torch.from_numpy(dets[:, 3]).cuda()

    for _ in range(50):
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
for n in [64, 128, 256, 512, 1000, 2000, 5000]:
    mean, std = bench(n)
    print(f"n={n:>5}: {mean*1000:>8.2f}us ± {std*1000:.2f}us")
