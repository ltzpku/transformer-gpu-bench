"""GPU latency benchmark for a single transformer layer."""
import inspect
import torch
from .models import load_layer, MODELS


def _forward_kwargs(layer, position_ids):
    """Return only the kwargs that this layer's forward() actually accepts."""
    params = inspect.signature(layer.forward).parameters
    kwargs = {}
    if "position_ids" in params:
        kwargs["position_ids"] = position_ids
    return kwargs


def _measure(layer, hidden_states, fwd_kwargs, warmup, iters):
    """Return average per-iteration latency in ms using CUDA events."""
    for _ in range(warmup):
        with torch.no_grad():
            layer(hidden_states, **fwd_kwargs)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        with torch.no_grad():
            layer(hidden_states, **fwd_kwargs)
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / iters


def run(model_key, batch_size=1, seq_len=2048, layer_idx=0,
        warmup=10, iters=100, device="cuda"):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")

    layer, config = load_layer(model_key, layer_idx)
    layer = layer.to(device).eval()

    B, S, H = batch_size, seq_len, config.hidden_size
    hidden_states = torch.randn(B, S, H, dtype=torch.float16, device=device)
    position_ids = torch.arange(S, device=device).unsqueeze(0).expand(B, -1)

    latency_ms = _measure(layer, hidden_states, _forward_kwargs(layer, position_ids),
                          warmup, iters)

    return {
        "model_key":   model_key,
        "model":       MODELS[model_key],
        "layer_idx":   layer_idx,
        "batch_size":  batch_size,
        "seq_len":     seq_len,
        "hidden_size": H,
        "latency_ms":  latency_ms,
        "gpu":         torch.cuda.get_device_name(0),
    }
