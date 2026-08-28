#!/bin/bash
# ============================================================================
# run_fix15_lora_6.sh — 配方修复 #15 第 1 步：LoRA 配方铺开（1001 步公平对照版）
# 每模型 1001 步 × t1 × seed2024 × lora.r=16 × lr=1e-4，save_model=False（不存 checkpoint）。
#
# 注意：qwen2-7b 已用完全相同的配方跑完（2026-08-22 02:37，run 目录
# Aug21-23:59-da8822fb，balanced_acc=0.231 部分有效），本脚本只跑其余 5 个模型，
# 避免重复浪费 2.6 小时。
#
# 用法（在 src/scripts 目录下）：
#   nohup bash run_fix15_lora_6.sh > ../fix15_lora_6models_1001.log 2>&1 &
#   tail -f ../fix15_lora_6models_1001.log       # 监控总进度
#   tail -f ../fix15_lora_<模型>.log              # 监控单个模型
#
# 预计总时长约 13 小时（单个 2-2.6 小时），一个失败不影响后续。
# ============================================================================

cd "$(dirname "$0")"
export PATH=/root/miniconda3/envs/PLLM/bin:$PATH   # ninja（DeepSpeed CPUAdam 编译需要）

PY=/root/miniconda3/envs/PLLM-C-tf43/bin/python

run_one() {
    local MODEL="$1"; local LOG="$2"
    echo "============================================================="
    echo "=== $MODEL START $(date '+%F %T') ==="
    echo "============================================================="
    "$PY" run_covid_llm_sft.py \
        data=covid19_china \
        data_file=covid19_processed.pkl \
        data.split=by_time \
        splits_type=base_splits \
        cont_fields=china_core \
        target=t1 \
        llm_base_model=$MODEL \
        lora.r=16 \
        lr=1e-4 \
        total_steps=1001 \
        eval_freq=50 \
        eq_batch_size=4 \
        save_model=False \
        use_deepspeed=True \
        use_int4=False \
        use_wandb=False \
        seed=2024 \
        'hydra.run.dir=temp/hydra/${now:%Y.%m.%d}/${now:%H.%M.%S}' \
        > "$LOG" 2>&1
    echo "=== $MODEL DONE exit=$? $(date '+%F %T') ==="
    echo
}

run_one qwen2-7b-instruct ../fix15_lora_qwen2-7b-instruct.log
run_one mistral-7b        ../fix15_lora_mistral-7b.log
run_one openllama-7b      ../fix15_lora_openllama-7b.log
run_one yi-6b             ../fix15_lora_yi-6b.log
run_one gemma2-9b-it      ../fix15_lora_gemma2-9b-it.log

echo "ALL_5_DONE $(date '+%F %T')"
