# Transformer GPU Benchmark

测试真实 LLM 架构的单层 transformer 在不同 NVIDIA GPU 上的延时性能。

支持的模型：
- **Llama** (Dense): meta-llama/Llama-2-7b-hf
- **DeepSeek** (MoE): deepseek-ai/deepseek-moe-16b-base
- **Qwen** (Dense): Qwen/Qwen2-7B

## 安装

```bash
pip install -e .
```

## 使用

```bash
# 测试 Llama 第 0 层
gpu-bench --model llama

# 测试 DeepSeek MoE 第 0 层
gpu-bench --model deepseek

# 测试 Qwen 第 5 层，自定义序列长度
gpu-bench --model qwen --layer-idx 5 --seq-len 4096

# 测试不同 batch size
gpu-bench --model llama --batch-size 4 --seq-len 2048
```

## 参数

- `--model`: 模型选择 (llama/deepseek/qwen)
- `--batch-size`: 批次大小（默认: 1）
- `--seq-len`: 序列长度（默认: 2048）
- `--layer-idx`: 测试第几层（默认: 0）
