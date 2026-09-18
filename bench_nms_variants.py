#!/usr/bin/env python3
"""对 3 个 NMS kernel 变体分别强制测试（通过临时 patch dispatch 逻辑）。

变体由 candidate_op.cc 的分发条件决定，本脚本自身不改源码：
  serial / global / shm 三选一，由调用方（bench_nms_variants.sh）在外部 patch。

生成器由环境变量 GEN 选择（两批数据必须分文件存档，不能混）：
  GEN=valid（默认）  dets[:, 4] = 0.9 —— score 在第 5 列，框合法，NMS 正常抑制
  GEN=buggy          dets[:, 3] = 0.9 —— score 覆盖 y2，框倒置，NMS 永不抑制

调用：bench_nms_variants.py <variant> <rep>
每轮结果 append 到 reps[rep]，results 取各轮 median。三个变体由 .sh 轮转执行，
保证同一轮内三次测量在时间上邻近，抵消 GPU 时钟漂移。

落盘：bench_results_valid/res_variant_<name>.json（valid 生成器）
      bench_results_valid/res_variant_<name>_buggygen.json（buggy 生成器）
"""

import json
import os
import sys
import time

import numpy as np
import jittor as jt

jt.flags.use_cuda = 1

SIZES = [64, 128, 256, 512, 1000, 2000, 5000, 10000, 20000]
SERIAL_MAX = 1000  # 串行 kernel 单 block 上限 1024 线程，n 大时会崩
OUTDIR = "/root/autodl-tmp/nkyolo/bench_results_valid"
GEN = os.environ.get("GEN", "valid")


def cuda_arch():
    """jittor 各版本暴露的名字不一样，取到哪个算哪个。"""
    for name in ("cuda_key", "cuda_compute_capability"):
        f = getattr(jt.compiler, name, None)
        if f is None:
            continue
        try:
            return f() if callable(f) else f
        except Exception:
            pass
    return None


def make_input(n):
    np.random.seed(42)
    dets = np.random.rand(n, 5).astype(np.float32)
    dets[:, :2] *= 100
    dets[:, 2:4] = dets[:, :2] + 5
    if GEN == "buggy":
        dets[:, 3] = 0.9
    else:
        dets[:, 4] = 0.9
    return jt.array(dets)


def bench(x, iters):
    n = x.shape[0]
    warmup = 20 if n <= 1000 else 10
    for _ in range(warmup):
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
    return float(np.mean(times)), float(np.std(times))


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "auto"
    rep = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    print(f"=== variant: {variant} rep {rep} (Jittor {jt.__version__}, GEN={GEN}) ===")

    rep_rows = {}
    for n in SIZES:
        if variant == "serial" and n > SERIAL_MAX:
            print(f"n={n:>6}: SKIP (serial kernel 单 block 上限 1024)")
            continue
        iters = 100 if n <= 2000 else 50
        if variant == "serial" and n >= 1000:
            iters = 20

        x = make_input(n)
        keep_rate = int(jt.nms(x, 0.5).shape[0]) / n  # 保留率随 n 变化，必须一并记录
        mean, std = bench(x, iters)
        rep_rows[str(n)] = {"mean_ms": mean, "std_ms": std, "iters": iters,
                            "keep_rate": keep_rate}
        print(f"n={n:>6}: {mean*1000:>9.1f}us ± {std*1000:.1f}us  保留率 {keep_rate:>5.1%}")

    suffix = "_buggygen" if GEN == "buggy" else ""
    out = f"{OUTDIR}/res_variant_{variant}{suffix}.json"

    # 读回已有轮次并 append（.sh 轮转调用，每轮覆盖写整个文件）
    if os.path.exists(out):
        doc = json.load(open(out))
    else:
        doc = {"script": "bench_nms_variants.py", "variant": variant,
               "generator": GEN,
               "box_gen": ("dets[:, 3] = 0.9 → y2 被覆盖，框倒置，NMS 空转"
                           if GEN == "buggy" else
                           "dets[:, 4] = 0.9 → score 在第 5 列，框合法"),
               "jittor": jt.__version__, "cuda_arch": cuda_arch(),
               "threshold": 0.5, "seed": 42, "sizes": SIZES,
               "gather_pin": os.environ.get("GATHER_PIN", "auto"),
               "gather_pin_note": "两臂的 gather 一律钉成 unroll，使 global/shm 的"
                                  "差异只来自 mask 阶段（global 分支不接收 statsp，"
                                  "不钉的话它的密度恒为 0，会自动选 unroll）",
               "metric": "per-round mean of iters wall-clock timings around jt.nms "
                         "(sort+mask+gather), ms; results = median across reps",
               "reps": {}}
    doc["reps"][str(rep)] = rep_rows

    # results = 各轮 median
    results = {}
    for n in rep_rows:
        vals = [r[n]["mean_ms"] for r in doc["reps"].values() if n in r]
        results[n] = {"mean_ms": float(np.median(vals)),
                      "round_ms": vals,
                      "iters": rep_rows[n]["iters"],
                      "keep_rate": rep_rows[n]["keep_rate"]}
    doc["results"] = results
    doc["n_reps"] = len(doc["reps"])

    json.dump(doc, open(out, "w"), indent=1)
    print(f"已写入 {out}（累计 {doc['n_reps']} 轮）")


if __name__ == "__main__":
    main()
