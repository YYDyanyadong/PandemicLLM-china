# PLLM-C 环境复现安装说明

> 适用：新机器（Ubuntu + NVIDIA GPU + CUDA 12.1 driver + 建议 48G 显存）
> 两个环境二选一或都装：`PLLM-C`（transformers 4.40，qwen2/mistral/openllama/yi 可用）
> 与 `PLLM-C-tf43`（transformers 4.46，全部模型可用，推荐直接用这个）

## 步骤

```bash
# 1. 建 conda 环境
conda create -n PLLM-C-tf43 python=3.10 -y
conda activate PLLM-C-tf43

# 2. 先装 GPU 版 torch（必须在装其他包之前！PyPI 默认是 CPU 版）
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
    --index-url https://download.pytorch.org/whl/cu121

# 3. 再装其余依赖（清洗版，已去除机器相关路径）
pip install -r requirements_PLLM-C-tf43-clean.txt

# 4. deepspeed 若源码编译失败（需要 gcc / CUDA toolkit / ninja）
conda install ninja -y
# 仍失败时用预编译 wheel（pip show torch 确认 cu121 后）：
# pip install deepspeed==0.13.5 --no-deps && 手动补其余 deepspeed 依赖
```

## 常见坑

| 坑 | 说明 |
|---|---|
| torch 装成 CPU 版 | 必须先跑第 2 步，且后续不要再 `pip install torch`（会覆盖） |
| `CUDA_HOME` 找不到 | deepspeed 编译需要：`export CUDA_HOME=/usr/local/cuda-12.1`（按实际路径） |
| ninja 报错 | `conda install ninja` 或保证 `which ninja` 能找到 |
| 模型下载 403 | 先在 HF 网页接受对应模型许可；项目已配置 hf-mirror 镜像端点 |

## 验证

```bash
python -c "import torch, transformers, deepspeed, peft; \
print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"
# 期望: 2.1.0+cu121 True 4.46.3
```

## 文件说明

- `requirements_PLLM-C-tf43-clean.txt` — 推荐环境（transformers 4.46.3），全部 6 模型可用
- `requirements_PLLM-C-clean.txt` — 4.40.0 版，仅 qwen2/mistral/openllama/yi
