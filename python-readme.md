# HELLM-Python Usage Guide

## Overview

This package provides two main functionalities:
1. **rotate_prefix_convert.py** - Prepare LLaMA models for HELLM (Hadamard rotation + TorchScript conversion)
2. **eval_perplexity_ckks.py** - Evaluate perplexity under CKKS noise simulation

## Quick Start

```bash
cd ~/hellm-python
pip install -r requirements.txt
```

## Quick Examples

```bash
# Rotate + convert for HELLM
cd ~/hellm-python
python rotate_prefix_convert.py \
    --model_path /path/to/Llama-2-7b-hf \
    --output_path ~/llama/llama-2-7b.pth \
    --compute_prefix

# CKKS perplexity evaluation
python eval_perplexity_ckks.py \
    --model_path /path/to/Llama-2-7b-hf \
    --delta_bitwidth 24

# Sweep bit precision 8-12
bash scripts/test_perplexity_ckks.sh
```

---

## 1. Model Rotation and Conversion

### Basic Usage

```python
# From command line
python rotate_prefix_convert.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --output_path ~/llama/llama-2-7b.pth
```

### With Prefix Token Computation

```python
python rotate_prefix_convert.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --output_path ~/llama/llama-2-7b.pth \
    --compute_prefix \
    --activation_type ckks \
    --outlier_threshold 32
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_path` | (required) | HuggingFace model path |
| `--output_path` | `~/llama/llama-2-7b.pth` | Output TorchScript path |
| `--compute_prefix` | False | Compute prefix tokens |
| `--activation_type` | `ckks` | Outlier detection target (`ckks`, `down_proj`, `hidden_state`) |
| `--outlier_threshold` | 32 | Threshold for prefix detection |
| `--rotate_mode` | `hadamard` | Rotation type (`hadamard`, `random`) |
| `--no_rotation` | False | Skip rotation (convert only) |
| `--calib_dataset` | `wikitext2` | Calibration dataset |
| `--calib_size` | 64 | Number of calibration samples |

### Output Format

The output TorchScript model contains:
- `tok_emb_w`: Token embeddings [32000, 4096]
- `norm_w`: Final layer norm [32, 128, 128]
- `output_w`: LM head [4096, 32000]
- `{i}_wq`, `{i}_wk`, `{i}_wv`, `{i}_wo`: Attention weights per layer
- `{i}_w1`, `{i}_w2`, `{i}_w3`: FFN weights per layer
- `{i}_atn_norm_w`, `{i}_ffn_norm_w`: Layer norms per layer
- `prefixed_tokens`: Computed prefix token IDs (if `--compute_prefix`)

### Use with HELLM C++

```bash
export HELLM_PTH_PATH=$HOME/llama/llama-2-7b.pth
./bin/convert  # or other HELLM executables
```

---

## 2. CKKS Perplexity Evaluation

### Basic Usage

```python
python eval_perplexity_ckks.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --output_dir ./log/ckks_test \
    --delta_bitwidth 24
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_path` | (required) | HuggingFace model path |
| `--output_dir` | `./output` | Output directory |
| `--N_bitwidth` | 16 | log2(N), polynomial degree |
| `--hamming_weight` | 192 | Secret key Hamming weight |
| `--delta_bitwidth` | 42 | Scaling factor bitwidth |
| `--rotation_mode` | `hadamard` | Rotation type |
| `--ppl_seqlen` | 2048 | Sequence length for perplexity |
| `--rmsnorm_noise_std` | 0.0 | RMSNorm noise injection |
| `--softmax_noise_std` | 0.0 | Softmax noise injection |
| `--activation_noise_std` | 0.0 | Activation noise injection |

### CKKS Precision Formula

```
fractional_bits = delta_bitwidth - log2(sqrt(N * hamming_weight))
```

With default N=65536 (N_bitwidth=16), h=192:
- `sqrt(N*h) ≈ 3547.5`
- `log2(sqrt(N*h)) ≈ 12`

| Delta Bitwidth | Fractional Bits | Precision |
|----------------|-----------------|-----------|
| 20 | 8 | ~0.4% |
| 21 | 9 | ~0.2% |
| 22 | 10 | ~0.1% |
| 23 | 11 | ~0.05% |
| 24 | 12 | ~0.02% |

### Bit Precision Sweep

```bash
bash scripts/test_perplexity_ckks.sh
```

This sweeps fractional bitwidth 8-12 and generates a summary report.

---

## 3. Python API Usage

### Using rotation_utils directly

```python
import torch
from transformers import AutoModelForCausalLM, AutoConfig
import utils.rotation_utils as rotation_utils

# Load model
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    torch_dtype=torch.float16,
    device_map='cpu'
)

# Apply rotation
rotation_utils.fuse_layer_norms(model)
rotation_utils.rotate_model(model, rotate_mode='hadamard', online=False)
model.half()

# Save state dict
torch.save(model.state_dict(), "rotated_model.pt")
```

### Computing prefix tokens

```python
from utils.data_utils import get_loaders
from utils.stat_utils import get_prefixed_tokens

# Load calibration data
cal_loader, _ = get_loaders("wikitext2", tokenizer, train_size=64, val_size=0, seed=42, seqlen=512)

# Get prefix tokens
prefix_tokens = get_prefixed_tokens(
    cal_loader, model, tokenizer, "Llama-2-7b-hf",
    outlier_threshold=32,
    activation_type='ckks'
)
print(f"Prefix tokens: {prefix_tokens}")
print(f"Decoded: {tokenizer.decode(prefix_tokens)}")
```

### CKKS noise injection

```python
from utils.ckks_utils import inject_noise_model
from utils.attribute_noise_injector import LinearLayerNoiseConfig

# Configure noise
noise_config = LinearLayerNoiseConfig(
    sqrt_Nh=3547.5,
    delta_bitwidth=24,
    fractional_bitwidth=12,
    injector=None
)

# Inject noise into model
inject_noise_model(model, noise_config)
```

---

## 4. Activation Types for Prefix Detection

| Type | Target | Description |
|------|--------|-------------|
| `ckks` | q, k, gate, hidden | All CKKS-sensitive operations (exp, invsqrt, silu) |
| `down_proj` | down_proj input | MLP down projection activations |
| `hidden_state` | layer input | Hidden states before RMSNorm |
| `swish` | gate_proj output | SiLU/Swish activation inputs |
| `q_k_up_gate` | q, k, up, gate | Attention Q/K and MLP up/gate |
| `all` | all above | Union of all activation points |

The `ckks` type is recommended for HELLM as it targets:
- **exp()**: Softmax attention (Q·K^T)
- **1/sqrt()**: RMSNorm variance
- **SiLU()**: MLP gating

---

## 5. File Structure

```
hellm-python/
├── rotate_prefix_convert.py    # Main: rotation + HELLM conversion
├── eval_perplexity_ckks.py     # Main: CKKS perplexity eval
├── requirements.txt
├── README.md
├── python-readme.md            # This file
├── scripts/
│   └── test_perplexity_ckks.sh
├── utils/
│   ├── rotation_utils.py       # Hadamard rotation
│   ├── data_utils.py           # Dataset loading
│   ├── model_utils.py          # Model utilities
│   ├── hadamard_utils.py       # Hadamard matrices
│   ├── stat_utils.py           # Prefix token computation
│   ├── ckks_utils.py           # CKKS noise injection
│   ├── attribute_noise_injector.py
│   ├── sink_utils.py           # Softmax sink analysis
│   ├── rmsnorm_utils.py        # RMSNorm analysis
│   └── train_utils.py          # Training utilities
├── train_utils/
│   ├── modeling_llama_CKKS.py  # LLaMA with CKKS noise
│   └── noisy_linear.py         # Noisy linear layer
├── eval_utils/
│   └── modeling_llama.py       # Custom LLaMA model
└── quantize/
    ├── int_linear_fake.py      # Fake quantized linear
    ├── quantizer.py            # Quantization utilities
    └── ...
```
