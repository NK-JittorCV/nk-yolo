#!/usr/bin/env python3
"""
消融测内存开销占比：
  1. memory-only cond: 读取与真实 IoU 完全相同的 8 个元素（x(i,0..3), x(j,0..3)），但只做加法
  2. full IoU cond:     真实 NMS 条件（8 次读 + ~20 flops 的 IoU 计算）

  T_full - T_mem ≈ 纯计算时间；T_mem ≈ 纯内存时间
"""

import time
import numpy as np
import jittor as jt

jt.flags.use_cuda = 1

# 与 jt.nms 内部一致的 IoU 表达式
IOU_COND = (
    'max((Tx)0,min(@x(j,3),@x(i,3))-max(@x(j,1),@x(i,1))+1)'
    '*max((Tx)0,min(@x(j,2),@x(i,2))-max(@x(j,0),@x(i,0))+1)'
    '/((@x(j,2)-@x(j,0)+1)*(@x(j,3)-@x(j,1)+1)'
    '+(@x(i,2)-@x(i,0)+1)*(@x(i,3)-@x(i,1)+1)'
    '-max((Tx)0,min(@x(j,3),@x(i,3))-max(@x(j,1),@x(i,1))+1)'
    '*max((Tx)0,min(@x(j,2),@x(i,2))-max(@x(j,0),@x(i,0))+1))'
    '>0.5'
)

# 相同 8 次读 + 只有一次加法（纯内存）
MEM_ONLY_COND = (
    '(@x(j,0)+@x(j,1)+@x(j,2)+@x(j,3)'
    '+@x(i,0)+@x(i,1)+@x(i,2)+@x(i,3))>1e30'
)


def bench_cond(dets, cond, iters):
    x = jt.array(dets)
    for _ in range(10):
        jt.candidate(x, cond)
    jt.sync_all()
    times = []
    for _ in range(iters):
        jt.sync_all()
        t0 = time.perf_counter()
        jt.candidate(x, cond)
        jt.sync_all()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    return np.mean(times), np.std(times)


print(f"Jittor {jt.__version__} — candidate op 消融 (GPU)")
print(f"{'n':>6} {'memory-only':>14} {'full IoU':>12} {'计算时间':>12} {'内存占比':>10} {'计算占比':>10}")
for n in [1000, 5000, 10000, 20000]:
    np.random.seed(42)
    dets = np.random.rand(n, 5).astype(np.float32)
    dets[:, :2] *= 100
    dets[:, 2:4] = dets[:, :2] + 5
    dets[:, 3] = 0.9
    dets = dets[np.argsort(-dets[:, 4])]  # 预排序，排除 argsort 影响

    iters = 100 if n <= 10000 else 50
    t_mem, s_mem = bench_cond(dets, MEM_ONLY_COND, iters)
    t_full, s_full = bench_cond(dets, IOU_COND, iters)
    t_compute = max(t_full - t_mem, 0)
    mem_pct = t_mem / t_full * 100
    comp_pct = t_compute / t_full * 100
    print(f"{n:>6} {t_mem*1000:>10.1f}us {t_full*1000:>8.1f}us "
          f"{t_compute*1000:>8.1f}us {mem_pct:>9.1f}% {comp_pct:>9.1f}%")
