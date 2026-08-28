#!/bin/bash
# ============================================================================
# run_fix15_3cls_smoke.sh — 配方修复 #15 方向 B 烟测：3 类标签 + LoRA + qwen2-7b
# 只跑 2 步（eval_freq=1），验证：
#   ① 3 类 pkl（covid19_processed_3cls.pkl）全链路可用
#   ② LoRA r=16 + lr=1e-4 正常开启
#   ③ 输出 run 目录完整（metrics_history / csv / hydra_cfg）
#
# 用法（在 src/scripts 目录下）：
#   bash run_fix15_3cls_smoke.sh
# ============================================================================

cd "$(dirname "$0")"
export PATH=/root/miniconda3/envs/PLLM/bin:$PATH                       # ninja
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512                   # 防碎片化 OOM

/root/miniconda3/envs/PLLM-C-tf43/bin/python run_covid_llm_sft.py \
    data=covid19_china \
    data_file=covid19_processed_3cls.pkl \
    data.split=by_time \
    splits_type=base_splits \
    cont_fields=china_core \
    target=t1 \
    llm_base_model=qwen2-7b \
    lora.r=16 \
    lr=1e-4 \
    total_steps=2 \
    eval_freq=1 \
    eq_batch_size=4 \
    save_model=False \
    use_deepspeed=True \
    use_int4=False \
    use_wandb=False \
    seed=2024 \
    'hydra.run.dir=temp/hydra/${now:%Y.%m.%d}/${now:%H.%M.%S}'
