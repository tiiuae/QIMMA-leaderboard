#!/usr/bin/env python3
"""Print "TP MAX_MODEL_LEN DTYPE" for MODEL_NAME on this node's GPUs (EvalPlus, FannOrFlop).

TP: the smallest size valid for the attention / KV heads, vocabulary, vision
heads and FP8 weight blocks that keeps <= 40 GB of weights per GPU. The model must
already be downloaded (hf download MODEL_NAME).
"""
import os
import sys
from transformers import AutoConfig

model = os.environ["MODEL_NAME"]
gpus = int(os.popen("nvidia-smi -L | wc -l").read().strip())
cfg = AutoConfig.from_pretrained(model, trust_remote_code=True)

def _read(obj, attr):
    """(found, value). Heterogeneous configs (Gemma-4) raise a non-AttributeError
    for per-layer attributes such as num_key_value_heads, which hasattr does not
    catch: return the sorted distinct per-layer values instead."""
    try:
        return True, getattr(obj, attr)
    except AttributeError:
        return False, None
    except Exception:
        values = set()
        for layer in getattr(obj, "per_layer_config", None) or []:
            try:
                values.add(getattr(layer, attr))
            except Exception:
                pass
        return True, (sorted(values) if values else None)

def get_attr(cfg, *attrs):
    for attr in attrs:
        found, value = _read(cfg, attr)
        if found:
            return value
        for nested_name in ["text_config", "language_config", "llm_config", "language_model_config", "vision_config"]:
            nested = _read(cfg, nested_name)[1]
            if nested is not None:
                found, value = _read(nested, attr)
                if found:
                    return value
    return None

def as_list(value):
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]

heads = get_attr(cfg, "num_attention_heads")
kv_heads = get_attr(cfg, "num_key_value_heads")
vocab = get_attr(cfg, "vocab_size")
vision_heads = get_attr(cfg, "num_heads")
max_model_len = get_attr(cfg, "max_position_embeddings")
dtype = get_attr(cfg, "torch_dtype", "dtype")

# Block-quantized FP8 weights need each TP slice of the MLP / expert layers to
# be a multiple of the quantization block (e.g. Qwen3.6-35B-A3B-FP8: 512 / 128).
quant = get_attr(cfg, "quantization_config") or {}
if not isinstance(quant, dict):
    quant = quant.to_dict() if hasattr(quant, "to_dict") else {}
block = (quant.get("weight_block_size") or [None, None])[1]
mlp_sizes = [s for s in (
    get_attr(cfg, "intermediate_size"),
    get_attr(cfg, "moe_intermediate_size"),
    get_attr(cfg, "shared_expert_intermediate_size"),
) if isinstance(s, int)]

max_model_len = min(max_model_len, 8192) if max_model_len is not None else 2048
dtype = "bfloat16" if str(dtype) in ("float32", "torch.float32") else "auto"

if heads is None:
    print(f"WARNING: could not find num_attention_heads for {model}", file=sys.stderr)
    print(1, max_model_len, dtype)
else:
    valid = [
        tp for tp in range(1, gpus + 1)
        if all(h % tp == 0 for h in as_list(heads))
        # vLLM needs KV heads divisible by TP, or TP divisible by KV heads
        # (replication); per-layer KV heads (Gemma-4) must all satisfy it.
        and all(k % tp == 0 or tp % k == 0 for k in as_list(kv_heads))
        and (vocab is None or vocab % tp == 0)
        and (vision_heads is None or vision_heads % tp == 0)
        and (block is None or all(s % (tp * block) == 0 for s in mlp_sizes))
    ]
    # Use the smallest valid TP that keeps <= 40 GB of weights per GPU (half an
    # H100, leaving room for the KV cache). Large TP for small models only adds
    # NCCL overhead and failure risk (MiniCPM5-1B hung at TP=8).
    import glob
    try:
        from huggingface_hub import snapshot_download
        snap = snapshot_download(model, local_files_only=True)
        wbytes = sum(os.path.getsize(f) for f in glob.glob(f"{snap}/**/*.safetensors", recursive=True))
    except Exception:
        wbytes = 0
    fits = [tp for tp in valid if wbytes and wbytes / tp <= 40e9]
    tp = min(fits) if fits else (max(valid) if valid else 1)
    print(f"weights {wbytes / 1e9:.1f} GB, valid TP {valid}", file=sys.stderr)
    print(tp, max_model_len, dtype)
