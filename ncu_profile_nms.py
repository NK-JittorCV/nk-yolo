#!/usr/bin/env python3
"""ncu profiling 目标脚本：warmup 后跑多次 NMS 供 ncu 采样。"""

import numpy as np
import jittor as jt

jt.flags.use_cuda = 1

np.random.seed(42)
dets = np.random.rand(10000, 5).astype(np.float32)
dets[:, :2] *= 100
dets[:, 2:4] = dets[:, :2] + 5
dets[:, 3] = 0.9
x = jt.array(dets)

# warmup（触发 JIT 编译，ncu 只采样后面的 launch）
for _ in range(30):
    jt.nms(x, 0.5)
    jt.sync_all()

# 供 ncu 采样的正式运行
for _ in range(10):
    jt.nms(x, 0.5)
    jt.sync_all()

print("done")
