#!/usr/bin/env python3
"""
NMS candidate op 的 Roofline 分析工具。

输入: n (候选框数), box_elems (每框元素数), measured_ms (实测 kernel 耗时)
输出: DRAM/L2 流量、带宽下限、算术强度、瓶颈判定

模型:
  - mask kernel (Phase 1): grid = nwords^2 个 block，每 block 64 线程
      DRAM 读:  每 block 首次读 col tile = 64 * box_elems * sizeof(Tx)
      DRAM 写:  每 block 写 64 word = 512B mask
      L2 读:    同一 tile 被 64 个 row 线程重复读 → L2 流量 = 64x DRAM 读
  - gather kernel (Phase 2): 单 block，读 mask n_selected * nwords * 8B
  - 硬件参数: RTX 4080 SUPER (HBM ~736 GB/s, L2 ~3 TB/s)

用法:
  python roofline_nms.py                # 全参数扫描 + 实测
  python roofline_nms.py --no-measure   # 只做解析分析
"""

import argparse
import time

import numpy as np
import jittor as jt

# RTX 4080 SUPER 硬件参数
HBM_BW = 736e9    # 736 GB/s
L2_BW = 3e12      # ~3 TB/s (估计)
TX_SIZE = 4       # float32


def roofline_analysis(n, box_elems, measured_ms=None):
    nwords = (n + 63) // 64
    nblocks = nwords * nwords
    mask_word_bytes = 8

    # DRAM 流量
    tile_bytes = 64 * box_elems * TX_SIZE
    dram_read = nblocks * tile_bytes
    dram_write = nblocks * 64 * mask_word_bytes
    dram_total = dram_read + dram_write

    # L2 流量（64 线程重复读同一 tile，+ mask 写走 L2 一次）
    l2_read = nblocks * 64 * tile_bytes
    l2_total = l2_read + dram_write

    # 计算量（每 pair 约 20 flops 的 IoU，只算上三角）
    flops = (n * n // 2) * 20

    # 带宽下限
    dram_floor_ms = dram_total / HBM_BW * 1000
    l2_floor_ms = l2_total / L2_BW * 1000

    # 算术强度
    ai_dram = flops / dram_total  # flops/byte (DRAM 视角)
    ai_l2 = flops / l2_total     # flops/byte (L2 视角)

    # 4080 SUPER 峰值算力 ~52 TFLOP/s fp32（roofline 拐点参考）
    peak_flops = 52e12
    ridge_dram = peak_flops / HBM_BW  # ~70.6 flops/byte
    ridge_l2 = peak_flops / L2_BW     # ~17.3 flops/byte

    result = {
        "n": n,
        "nwords": nwords,
        "nblocks": nblocks,
        "dram_read_mb": dram_read / 1e6,
        "dram_write_mb": dram_write / 1e6,
        "dram_total_mb": dram_total / 1e6,
        "l2_total_mb": l2_total / 1e6,
        "dram_floor_ms": dram_floor_ms,
        "l2_floor_ms": l2_floor_ms,
        "ai_dram": ai_dram,
        "ai_l2": ai_l2,
        "ridge_dram": ridge_dram,
        "ridge_l2": ridge_l2,
    }
    if measured_ms is not None:
        result["measured_ms"] = measured_ms
        result["dram_util_pct"] = dram_floor_ms / measured_ms * 100
        result["l2_util_pct"] = l2_floor_ms / measured_ms * 100
        # 瓶颈判定
        if ai_dram < ridge_dram:
            result["bound"] = "memory-bound (DRAM 视角在拐点左)"
        else:
            result["bound"] = "compute-bound (DRAM 视角在拐点右)"
    return result


def measure(n, iters=50):
    """实测 mask kernel 耗时（n>512 走两阶段路径）。"""
    jt.flags.use_cuda = 1
    np.random.seed(42)
    dets = np.random.rand(n, 5).astype(np.float32)
    dets[:, :2] *= 100
    dets[:, 2:4] = dets[:, :2] + 5
    dets[:, 3] = 0.9
    dets = dets[np.argsort(-dets[:, 4])]
    x = jt.array(dets)
    for _ in range(20):
        jt.candidate(x, '(@x(j,0)+@x(i,0))>1e30')
    jt.sync_all()
    times = []
    for _ in range(iters):
        jt.sync_all()
        t0 = time.perf_counter()
        jt.candidate(x, '(@x(j,0)+@x(i,0))>1e30')
        jt.sync_all()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    return np.mean(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-measure", action="store_true", help="只解析分析不实测")
    parser.add_argument("--box-elems", type=int, default=5)
    args = parser.parse_args()

    sizes = [1000, 5000, 10000, 20000]
    print(f"\n{'='*100}")
    print(f"  NMS mask kernel Roofline 分析 (box_elems={args.box_elems}, RTX 4080 SUPER)")
    print(f"  HBM 带宽 {HBM_BW/1e9:.0f} GB/s | L2 带宽 ~{L2_BW/1e12:.0f} TB/s | 峰值算力 52 TFLOP/s")
    print(f"{'='*100}")

    header = f"{'n':>6} {'DRAM流量':>10} {'L2流量':>9} {'DRAM下限':>9} {'L2下限':>8} {'AI(DRAM)':>10} {'拐点':>7}"
    if not args.no_measure:
        header += f" {'实测':>9} {'DRAM利用':>9} {'L2利用':>8}"
    print(header)
    print("-" * len(header))

    for n in sizes:
        measured = None if args.no_measure else measure(n)
        r = roofline_analysis(n, args.box_elems, measured)
        line = (f"{n:>6} {r['dram_total_mb']:>8.0f}MB {r['l2_total_mb']:>7.0f}MB "
                f"{r['dram_floor_ms']*1000:>7.0f}us {r['l2_floor_ms']*1000:>6.0f}us "
                f"{r['ai_dram']:>8.1f}f/B {r['ridge_dram']:>5.0f}f/B")
        if measured is not None:
            line += (f" {measured*1000:>7.0f}us {r['dram_util_pct']:>8.1f}% "
                     f"{r['l2_util_pct']:>7.1f}%")
        print(line)

    print(f"\n判定标准: AI < 拐点({52e12/HBM_BW:.0f} f/B) → memory-bound")
    if not args.no_measure:
        print("DRAM利用 < 100% 且 L2利用高 → L2 延迟/带宽瓶颈，非 DRAM 瓶颈")


if __name__ == "__main__":
    main()
