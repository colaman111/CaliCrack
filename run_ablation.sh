#!/bin/bash
# CaliCrack 消融实验跑批脚本 — 顺序跑 5 个实验，每个独立日志/存档，失败不中断后续。
# 规则: never-overwrite-training-runs -> 每个实验唯一 exp 名; 每个实验结束记录结果。
# 用法: bash run_ablation.sh <start_index>   (可选, 从第几个实验开始, 1-based)
set -u

cd "$(dirname "$0")"
# CaliCrack 消融实验跑批脚本 — 顺序跑 5 个实验，每个独立日志/存档，失败不中断后续。
# 规则: never-overwrite-training-runs -> 每个实验唯一 exp 名; 每个实验结束记录结果。
# 用法: bash run_ablation.sh <start_index>   (可选, 从第几个实验开始, 1-based)
# 环境变量: PY(默认 python3) DS(必填, DeepCrack 数据目录) EPOCHS(默认 50)
PY=${PY:-python3}
DS=${DS:?please set DS=/path/to/DeepCrack/data/root}
EPOCHS=${EPOCHS:-50}

# exp02 纯基线 | exp03 提出方案 | exp04 delta 变大 | exp05 ratio 放大 | exp06 + 幻觉惩罚
# args: name tcl_ratio tcl_delta w_hallu use_hallu
EXPS=(
  "exp02_baseline      0.0 2.0 0.0 no"
  "exp03_tcl03_d2      0.3 2.0 0.0 no"
  "exp04_tcl03_d4      0.3 4.0 0.0 no"
  "exp05_tcl10_d2      1.0 2.0 0.0 no"
  "exp06_tcl_hallu     0.3 2.0 1.0 yes"
)

START=${1:-1}
mkdir -p runlogs checkpoints

for i in "${!EXPS[@]}"; do
  idx=$((i+1))
  [ $idx -lt $START ] && continue
  read -r name tcl_ratio tcl_delta w_hallu use_hallu <<< "${EXPS[$i]}"
  echo "==== [$(date '+%F %T')] START $name (idx=$idx) ===="
  log="runlogs/${name}.log"
  : > "$log"

  hallu_args=""
  if [ "$use_hallu" = "yes" ]; then
    hallu_args="--TCL_w_hallu $w_hallu --TCL_use_hallu"
  fi

  "$PY" -u main.py \
    --dataset_path "$DS" \
    --batch_size_train 1 --batch_size_test 1 \
    --epochs $EPOCHS --num_threads 0 \
    --output_dir "./checkpoints/$name" \
    --TCL_ratio "$tcl_ratio" --TCL_delta "$tcl_delta" $hallu_args \
    --lr 5e-4 \
    >> "$log" 2>&1
  ec=$?
  echo "==== [$(date '+%F %T')] END $name exit=$ec ====" >> "$log"
  echo "==== [$(date '+%F %T')] END $name exit=$ec ===="
done
echo "ALL DONE"
