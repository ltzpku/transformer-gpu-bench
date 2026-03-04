"""CLI for transformer layer GPU benchmark."""
import argparse
from .benchmark import run
from .models import MODELS


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark a single transformer layer on GPU (random weights, no download)."
    )
    parser.add_argument("--model", choices=list(MODELS), default="llama",
                        help="Model architecture to benchmark (default: llama)")
    parser.add_argument("--all", dest="run_all", action="store_true",
                        help="Run all models sequentially")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len",    type=int, default=2048)
    parser.add_argument("--layer-idx",  type=int, default=0)
    parser.add_argument("--warmup",     type=int, default=10)
    parser.add_argument("--iters",      type=int, default=100)
    args = parser.parse_args()

    keys = list(MODELS) if args.run_all else [args.model]

    for key in keys:
        print(f"\nLoading {key} (layer {args.layer_idx})...")
        result = run(
            model_key=key,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            layer_idx=args.layer_idx,
            warmup=args.warmup,
            iters=args.iters,
        )
        print(f"  GPU:     {result['gpu']}")
        print(f"  Model:   {result['model']}")
        print(f"  Config:  batch={result['batch_size']}  seq={result['seq_len']}"
              f"  hidden={result['hidden_size']}  layer={result['layer_idx']}")
        print(f"  Latency: {result['latency_ms']:.3f} ms")


if __name__ == "__main__":
    main()
