#!/bin/bash
# ============================================================================
# run_fix15_lora_cw_6.sh — 配方修复 #15 第 2 步：类别加权版，6 模型全跑
# 每模型 LoRA r=16 + lr=1e-4 + class_weight=inverse + 1001 步 × t1 × seed2024，
# save_model=False（不存 checkpoint）。
#
# 与第 1 步 LoRA 版（全部完成）唯一区别：多一个 class_weight=inverse。
# 作用：对少数类（STABLE/MOD-DEC/MOD-INC）反频升权，解决 LoRA 版长尾 3 类 0 预测的问题。
#
# 注意：gemma2-9b-it 需带 PYTORCH_CUDA_ALLOC_CONF 防碎片化 OOM（词表大，loss 张量 8.4G）。
#
# 用法（在 src/scripts 目录下）：
#   nohup bash run_fix15_lora_cw_6.sh > ../fix15_lora_cw_6models.log 2>&1 &
#   tail -f ../fix15_lora_cw_6models.log        # 监控总进度
#   tail -f ../fix15_lora_cw_<模型>.log          # 监控单个模型
#
# 预计总时长 15-16 小时（单个 2.2-3.1h，gemma2 最慢），一个失败不影响后续。
# ============================================================================

cd "$(dirname "$0")"
export PATH=/root/miniconda3/envs/PLLM/bin:$PATH                       # ninja
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512                   # 防碎片化 OOM（gemma2）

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
        class_weight=inverse \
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

run_one qwen2-7b          ../fix15_lora_cw_qwen2-7b.log
run_one qwen2-7b-instruct ../fix15_lora_cw_qwen2-7b-instruct.log
run_one mistral-7b        ../fix15_lora_cw_mistral-7b.log
run_one openllama-7b      ../fix15_lora_cw_openllama-7b.log
run_one yi-6b             ../fix15_lora_cw_yi-6b.log
run_one gemma2-9b-it      ../fix15_lora_cw_gemma2-9b-it.log

echo "ALL_6_DONE $(date '+%F %T')"
