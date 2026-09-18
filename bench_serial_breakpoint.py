#!/usr/bin/env python3
"""
验证 512 串行断点：在同一进程内交替测量当前配置与（需外部切换的）对照配置。
用法: python bench_serial_breakpoint.py <label>
输出: n=128/256/512/1024 的耗时（多次重复中位数，抗漂移）
"""

import sys
import time

import numpy as np
import jittor as jt

jt.flags.use_cuda = 1

label = sys.argv[1] if len(sys.argv) > 1 else "?"


def bench(n, iters=300, reps=3):
    np.random.seed(42)
    dets = np.random.rand(n, 5).astype(np.float32)
    dets[:, :2] *= 100
    dets[:, 2:4] = dets[:, :2] + 5
    dets[:, 3] = 0.9
    dets = dets[np.argsort(-dets[:, 4])]
    x = jt.array(dets)

    for _ in range(30):
        jt.candidate(x, '(@x(j,0)+@x(i,0))>1e30')
    jt.sync_all()

    medians = []
    for _ in range(reps):
        times = []
        for _ in range(iters):
            jt.sync_all()
            t0 = time.perf_counter()
            jt.candidate(x, '(@x(j,0)+@x(i,0))>1e30')
            jt.sync_all()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)
        medians.append(np.median(times))
    return np.mean(medians), np.std(medians)


print(f"=== {label} (Jittor {jt.__version__}) ===")
for n in [128, 256, 512, 1024]:
    mean, std = bench(n)
    print(f"n={n:>5}: {mean*1000:>8.1f}us ± {std*1000:.1f}us")
