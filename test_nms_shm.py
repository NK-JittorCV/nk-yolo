#!/usr/bin/env python3
"""验证共享内存 NMS 正确性并对比性能（CPU 参考 vs GPU 新版）。"""

import time
import numpy as np
import jittor as jt

jt.flags.use_cuda = 1


def nms_cpu_reference(dets, thresh):
    """串行 CPU NMS 参考实现（与 jt.nms 语义一致）。"""
    x1 = dets[:, 0]; y1 = dets[:, 1]; x2 = dets[:, 2]; y2 = dets[:, 3]
    scores = dets[:, 4]
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        area_i = (x2[i] - x1[i] + 1) * (y2[i] - y1[i] + 1)
        area_rest = (x2[order[1:]] - x1[order[1:]] + 1) * (y2[order[1:]] - y1[order[1:]] + 1)
        iou = inter / (area_i + area_rest - inter)
        order = order[1:][iou <= thresh]
    return np.array(sorted(keep))


def main():
    print(f"Jittor {jt.__version__}")

    # === 正确性测试 ===
    for n in [100, 1000, 5000]:
        np.random.seed(42)
        dets = np.random.rand(n, 5).astype(np.float32)
        dets[:, :2] *= 100
        dets[:, 2:4] = dets[:, :2] + 5

        ref = nms_cpu_reference(dets, 0.5)
        gpu = np.sort(jt.nms(jt.array(dets), 0.5).numpy())
        jt.sync_all()
        match = np.array_equal(ref, gpu)
        print(f"n={n:>5}: CPU={len(ref):>4} GPU={len(gpu):>4} match={match}")
        if not match:
            print(f"  mismatch! ref[:10]={ref[:10]} gpu[:10]={gpu[:10]}")
            return

    # === 性能测试 ===
    print("\n=== GPU NMS 性能 (n=10000, 100 iters) ===")
    np.random.seed(42)
    dets = np.random.rand(10000, 5).astype(np.float32)
    dets[:, :2] *= 100
    dets[:, 2:4] = dets[:, :2] + 5
    x = jt.array(dets)

    # warmup
    for _ in range(10):
        jt.nms(x, 0.5)
    jt.sync_all()

    times = []
    for _ in range(100):
        jt.sync_all()
        t0 = time.perf_counter()
        jt.nms(x, 0.5)
        jt.sync_all()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"nms 平均耗时: {np.mean(times):.3f}ms ± {np.std(times):.3f}ms")


if __name__ == "__main__":
    main()
