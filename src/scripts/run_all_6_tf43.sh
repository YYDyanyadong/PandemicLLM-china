#!/bin/bash
# ============================================================================
# run_all_6_tf43.sh — 用 PLLM-C-tf43（transformers 4.46.3）依次训练全部 6 个模型
# 每个 1001 步 × t1 × seed2024，统一新环境，保证跨模型可比性。
#
# 用法（在 src/scripts 目录下，或用绝对路径）：
#   nohup bash run_all_6_tf43.sh > ../train_6models_chain.log 2>&1 &
#   tail -f ../train_6models_chain.log          # 监控总进度
#   tail -f ../train_<模型>_t1_1001.log         # 监控单个模型
#
# 环境说明：全部使用 PLLM-C-tf43（克隆自 PLLM-C + transformers 4.46.3）。
# 2026-08-19 回归验证：6 个模型在 tf43 下全部冒烟通过，loss 量级与 4.40 一致。
# 注意：qwen2-7b / openllama-7b / yi-6b 此前在 4.40 下完成的 run 作废，以本脚本产出为准。
# 预计总时长 12-15 小时（单个约 2-2.5 小时），一个失败不影响后续。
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
        lr=1e-5 \
        total_steps=1001 \
        eval_freq=50 \
        eq_batch_size=4 \
        save_model=True \
        use_deepspeed=True \
        use_int4=False \
        use_wandb=False \
        seed=2024 \
        'hydra.run.dir=temp/hydra/${now:%Y.%m.%d}/${now:%H.%M.%S}' \
        > "$LOG" 2>&1
    echo "=== $MODEL DONE exit=$? $(date '+%F %T') ==="
    echo
}

run_one qwen2-7b           ../train_tf43_qwen2-7b_t1_1001.log
run_one qwen2-7b-instruct  ../train_tf43_qwen2-7b-instruct_t1_1001.log
run_one mistral-7b         ../train_tf43_mistral-7b_t1_1001.log
run_one openllama-7b       ../train_tf43_openllama-7b_t1_1001.log
run_one yi-6b              ../train_tf43_yi-6b_t1_1001.log
run_one gemma2-9b-it       ../train_tf43_gemma2-9b-it_t1_1001.log

echo "ALL_6_DONE $(date '+%F %T')"
