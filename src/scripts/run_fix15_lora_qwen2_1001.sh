#!/bin/bash
# ============================================================================
# run_fix15_lora_qwen2_1001.sh — 配方修复 #15 第 1 步（1001 步公平对照版）
# qwen2-7b × LoRA r=16 × lr=1e-4 × 1001 步（与冻结基线同步数）× save_model=False。
# 对照：冻结基线 1001 步（balanced_acc=0.203 坍缩）与 LoRA 301 步（0.200 坍缩）。
#
# 用法：
#   nohup bash run_fix15_lora_qwen2_1001.sh > ../fix15_lora_qwen2-7b_1001.log 2>&1 &
#   tail -f ../fix15_lora_qwen2-7b_1001.log
#
# 预计时长约 2.5 小时。
# ============================================================================

cd "$(dirname "$0")"
export PATH=/root/miniconda3/envs/PLLM/bin:$PATH   # ninja（DeepSpeed CPUAdam 编译需要）

/root/miniconda3/envs/PLLM-C-tf43/bin/python run_covid_llm_sft.py \
    data=covid19_china \
    data_file=covid19_processed.pkl \
    data.split=by_time \
    splits_type=base_splits \
    cont_fields=china_core \
    target=t1 \
    llm_base_model=qwen2-7b \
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
    'hydra.run.dir=temp/hydra/${now:%Y.%m.%d}/${now:%H.%M.%S}'
