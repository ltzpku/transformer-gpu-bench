# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Transformer GPU benchmark tool for measuring latency of transformer modules on different NVIDIA GPUs (H-series, B-series, etc.).

## Development Commands

```bash
# Install in development mode
pip install -e .

# Run benchmark with default settings
gpu-bench

# Run with custom parameters
gpu-bench --batch-size 16 --seq-len 1024 --hidden-size 1024 --num-heads 16
```

## Architecture

- `gpu_bench/modules.py`: Transformer module implementations (MultiHeadAttention)
- `gpu_bench/benchmark.py`: Benchmark runner with warmup and timing logic
- `gpu_bench/cli.py`: Command-line interface
