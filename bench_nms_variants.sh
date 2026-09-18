#!/bin/bash
# 强制测试 3 个 NMS kernel 变体：serial / bitmask-global / bitmask-shm
# 通过临时修改 candidate_op.cc 的分发条件实现，测完还原。
#
# 轮转设计：ROUNDS 轮，每轮依次跑 serial/global/shm。同一轮内三次测量时间邻近，
# 抵消 GPU 时钟漂移；py 端把每轮结果 append 到 reps[]，results 取各轮 median。
# 每轮重新 patch 回同一份源码，jittor 按源码 hash 命中缓存，不重复编译。
#
# 安全措施：备份放在 bench_results_valid/（不放 /tmp，避免并行 job 互相覆盖），
# 并用 trap 保证即使中途失败/中断也还原；结束时比对 md5。
#
# 生成器由环境变量 GEN 透传给 py：valid（默认，框合法）/ buggy（历史倒置框），
# 两批数据落到不同文件名。

set -u

GEN=${GEN:-valid}
export GEN
ROUNDS=${ROUNDS:-3}
GATHER_PIN=${GATHER_PIN:-unroll}
export GATHER_PIN
echo "########## generator: GEN=$GEN, rounds: $ROUNDS, gather pin: $GATHER_PIN ##########"

ROOT=/root/autodl-tmp/nkyolo
CC=$ROOT/nk-yolo/third_party/jittor/python/jittor/src/ops/candidate_op.cc
BACKUP=$ROOT/bench_results_valid/candidate_op.cc.orig
PY=/root/miniconda3/envs/jittor/bin/python

# ninja 只装在 ultralytics env 里，torch 的 load_inline 走 PATH 找它
export PATH=/root/miniconda3/envs/ultralytics/bin:$PATH

ORIG_MD5=$(md5sum "$CC" | cut -d' ' -f1)
cp "$CC" "$BACKUP"

restore() {
    cp "$BACKUP" "$CC"
    echo "已还原 candidate_op.cc (md5 $(md5sum "$CC" | cut -d' ' -f1))"
}
trap restore EXIT

# 旧数据挪开存档，避免被新格式覆盖。
# 上一批是 gather 未固定的（auto 分发）——两臂 gather 不同，数据被污染，
# 保留为 .gather_auto.json 仅作对照，不可引用。
SUFFIX=""; [ "$GEN" = "buggy" ] && SUFFIX="_buggygen"
for v in serial global shm; do
    F=$ROOT/bench_results_valid/res_variant_${v}${SUFFIX}.json
    [ -f "$F" ] && mv "$F" "${F%.json}.gather_auto.json"
done

run() {  # $1=变体名  $2=sed 替换表达式  $3=说明  $4=轮次
    cp "$BACKUP" "$CC"
    sed -i "$2" "$CC"
    if ! grep -q "$3" "$CC"; then
        echo "!! patch 未生效（找不到 $3），跳过 $1" >&2
        return 1
    fi

    # 固定 gather 策略，否则 global 与 shm 两臂的 gather kernel 也会不同：
    # global 分支调用 candidate_mask_kernel 时不传 statsp，统计量保持哨兵值，
    # 密度恒算成 0 → use_ffsll=false（unroll）；而 shm 分支能算出真实密度。
    # 于是密集输入下 shm 臂走 ffsll、global 臂走 unroll，"收益"里混进了 gather 的差异。
    # 这里把两臂都钉在 unroll，使差异只来自 mask 阶段。
    sed -i 's/bool use_ffsll = density > 18\.0f;/bool use_ffsll = false;/' "$CC"
    if ! grep -q 'bool use_ffsll = false;' "$CC"; then
        echo "!! gather pin 未生效，跳过 $1" >&2
        return 1
    fi

    echo ""
    echo "############ round $4 / variant: $1 ############"
    $PY "$ROOT/nk-yolo/bench_nms_variants.py" "$1" "$4"
}

for r in $(seq 1 "$ROUNDS"); do
    run serial 's/if (xshape0 > 0 \&\& xshape0 <= 512)/if (xshape0 > 0 \&\& xshape0 <= 100000)/' 'xshape0 <= 100000' "$r"
    run global 's/if (tile_bytes <= 48 \* 1024)/if (false \&\& tile_bytes <= 48 * 1024)/' 'if (false' "$r"
    run shm    's/if (tile_bytes <= 48 \* 1024)/if (true)/' 'if (true)' "$r"
done

# trap 会还原；这里再显式确认一次
restore
trap - EXIT

if [ "$(md5sum "$CC" | cut -d' ' -f1)" != "$ORIG_MD5" ]; then
    echo "!! 还原后 md5 与原始不符，请检查 $CC" >&2
    exit 1
fi
echo "md5 校验通过：$ORIG_MD5"
