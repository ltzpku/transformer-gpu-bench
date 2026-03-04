"""Load a single transformer layer from LLM config — no weight download."""
import torch
from transformers import AutoConfig, AutoModelForCausalLM

# Model registry: key -> HuggingFace model ID
MODELS = {
    "llama":    "meta-llama/Llama-3.1-8B",       # dense  | GQA, SwiGLU, RoPE
    "deepseek": "deepseek-ai/DeepSeek-V2-Lite",   # MoE    | MLA attention, sparse FFN
    "qwen":     "Qwen/Qwen2.5-7B",                # dense  | GQA, SwiGLU, RoPE
}


def load_layer(model_key, layer_idx=0):
    """Download config.json only (~few KB), return a single layer with random fp16 weights.

    The full model is instantiated on meta device (zero RAM/VRAM), then only
    the target layer is materialized with real storage via to_empty().
    Actual weight values are irrelevant for hardware latency benchmarking.
    """
    if model_key not in MODELS:
        raise ValueError(f"Unknown model '{model_key}'. Choose from: {list(MODELS)}")

    config = AutoConfig.from_pretrained(MODELS[model_key], trust_remote_code=True)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)

    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layer = model.model.layers[layer_idx]      # Llama, Qwen, DeepSeek
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layer = model.transformer.h[layer_idx]     # GPT-style fallback
    else:
        raise ValueError(f"Unsupported model structure: {type(model).__name__}")

    # Materialize only this layer with uninitialized fp16 storage on CPU
    return layer.to_empty(device="cpu").half(), config
