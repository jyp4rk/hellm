# HELLM-Python

Minimal Python package for HELLM (Homomorphic Encryption for LLM) model preparation and CKKS perplexity evaluation.

## Features

1. **rotate_prefix_convert.py** - Compute prefix tokens, apply Hadamard rotation, and convert to HELLM TorchScript format
2. **eval_perplexity_ckks.py** - Evaluate perplexity with CKKS noise simulation

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Rotate and Convert Model for HELLM

```bash
python rotate_prefix_convert.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --output_path ~/llama/llama-2-7b.pth \
    --compute_prefix \
    --activation_type ckks \
    --outlier_threshold 32
```

This will:
- Load the HuggingFace LLaMA model
- Compute prefix tokens using wikitext2 (targets CKKS-sensitive operations: exp, invsqrt, silu)
- Apply Hadamard rotation
- Convert to HELLM TorchScript format
- Save to the specified output path

**Arguments:**
- `--model_path`: Path to HuggingFace model
- `--output_path`: Output path for TorchScript model (default: `~/llama/llama-2-7b.pth`)
- `--compute_prefix`: Enable prefix token computation
- `--activation_type`: Activation type for outlier detection (`ckks`, `down_proj`, `hidden_state`, etc.)
- `--outlier_threshold`: Threshold for prefix token detection (default: 32)
- `--no_rotation`: Skip rotation (just convert)

**Use with HELLM:**
```bash
export HELLM_PTH_PATH=$HOME/llama/llama-2-7b.pth
```

### 2. Evaluate CKKS Perplexity

**Single precision test:**
```bash
python eval_perplexity_ckks.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --output_dir ./log/ckks_test \
    --N_bitwidth 16 \
    --hamming_weight 192 \
    --delta_bitwidth 24
```

**Sweep bit precision (8-12 bits):**
```bash
bash scripts/test_perplexity_ckks.sh
```

This sweeps fractional bitwidth from 8 to 12 bits (delta_bitwidth 20-24) and generates a summary report.

## Package Structure

```
hellm-python/
├── rotate_prefix_convert.py    # Model rotation and HELLM conversion
├── eval_perplexity_ckks.py     # CKKS perplexity evaluation
├── requirements.txt
├── README.md
├── scripts/
│   └── test_perplexity_ckks.sh # Bit precision sweep script
├── utils/
│   ├── rotation_utils.py       # Hadamard rotation
│   ├── data_utils.py           # Dataset loading
│   ├── model_utils.py          # Model utilities
│   ├── hadamard_utils.py       # Hadamard matrices
│   ├── stat_utils.py           # Statistics and prefix computation
│   ├── ckks_utils.py           # CKKS noise injection
│   └── ...
├── train_utils/
│   ├── modeling_llama_CKKS.py  # LLaMA model with CKKS noise
│   └── noisy_linear.py         # Noisy linear layer
└── eval_utils/
    └── modeling_llama.py       # Custom LLaMA model
```

## CKKS Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| N_bitwidth | Polynomial degree N = 2^N_bitwidth | 16 |
| hamming_weight | Secret key Hamming weight | 192 |
| delta_bitwidth | Scaling factor bitwidth | 24 |

**Fractional bitwidth** (precision) is computed as:
```
fractional_bits = delta_bitwidth - log2(sqrt(N * hamming_weight))
```

With default N=65536, h=192: `log2(sqrt(N*h)) ≈ 12`

So delta_bitwidth=24 gives ~12-bit fractional precision.
