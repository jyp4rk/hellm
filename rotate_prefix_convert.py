"""
Rotate and convert LLaMA model for HELLM.

This script:
1. Loads a HuggingFace LLaMA model
2. Computes prefix tokens using wikitext2 dataset
3. Applies Hadamard rotation (fuses layer norms + rotates)
4. Converts to HELLM TorchScript format
5. Saves to ~/llama/llama-2-7b.pth

Usage:
    python rotate_prefix_convert.py --model_path meta-llama/Llama-2-7b-hf \
        --output_path ~/llama/llama-2-7b.pth
"""

import os
import sys
import argparse
import torch
import numpy as np
import random
from pathlib import Path
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM

# Import from PrefixQuant project
import utils.rotation_utils as rotation_utils
from utils.data_utils import get_loaders
from utils.stat_utils import get_prefixed_tokens


# HELLM model dimensions (LLaMA-2 7B)
DIM: int = 4096
HIDDEN_DIM: int = 11008
N_VOCAB: int = 32000
N_LAYERS: int = 32
MAX_SEQ_LEN: int = 128
SUBMATRIX_DIM: int = 128


class Container(torch.nn.Module):
    """Container module to hold model weights for TorchScript serialization."""
    def __init__(self):
        super().__init__()

    def add(self, key: str, value: torch.Tensor):
        setattr(self, key, value)


def convert(weight: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """
    Convert weight matrix to HELLM submatrix format.

    Args:
        weight: Weight tensor of shape [out_features, in_features]
        height: Output dimension (out_features)
        width: Input dimension (in_features)

    Returns:
        Reshaped tensor for HELLM format
    """
    return (
        weight.transpose(0, 1)
        .view(
            height // SUBMATRIX_DIM,
            SUBMATRIX_DIM,
            width // SUBMATRIX_DIM,
            SUBMATRIX_DIM,
        )
        .transpose(1, 2)
    )


def convert_norm(weight: torch.Tensor) -> torch.Tensor:
    """
    Convert normalization weight to HELLM format.

    Args:
        weight: Norm weight tensor of shape [dim]

    Returns:
        Reshaped tensor for HELLM format
    """
    return (
        weight.repeat(MAX_SEQ_LEN, 1)
        .view(MAX_SEQ_LEN, DIM // SUBMATRIX_DIM, SUBMATRIX_DIM)
        .transpose(0, 1)
    )


def get_norm_weight(model, layer_idx, norm_type):
    """
    Get normalization weight, handling both original and fused RMSNorm.

    After rotation, RMSNorm is replaced with RMSN (identity-like).
    We need to return ones in that case.

    Args:
        model: The model
        layer_idx: Layer index (-1 for final norm)
        norm_type: 'input' for attention norm, 'post' for FFN norm, 'final' for final norm

    Returns:
        Norm weight tensor
    """
    if norm_type == 'final':
        norm = model.model.norm
    elif norm_type == 'input':
        norm = model.model.layers[layer_idx].input_layernorm
    elif norm_type == 'post':
        norm = model.model.layers[layer_idx].post_attention_layernorm
    else:
        raise ValueError(f"Unknown norm_type: {norm_type}")

    # Check if it's the fused RMSN (has weight but it's all ones)
    if hasattr(norm, 'weight'):
        return norm.weight.data
    else:
        # RMSN class after fusion - return ones
        return torch.ones(DIM, dtype=torch.float16)


def convert_hf_to_hellm(model, output_path, prefixed_tokens=None, logger=None):
    """
    Convert HuggingFace LLaMA model to HELLM TorchScript format.

    Args:
        model: HuggingFace model (after rotation)
        output_path: Path to save the TorchScript model
        prefixed_tokens: List of prefix token IDs (optional, saved as metadata)
        logger: Logger instance
    """
    def log(msg):
        if logger:
            logger.info(msg)
        else:
            print(msg)

    log("Converting model to HELLM format...")

    container = Container()
    sd = model.state_dict()

    # Token embeddings
    log("  Converting token embeddings...")
    container.add("tok_emb_w", sd["model.embed_tokens.weight"])

    # Final layer norm
    log("  Converting final norm...")
    norm_w = get_norm_weight(model, -1, 'final')
    container.add("norm_w", convert_norm(norm_w))

    # Output projection (lm_head)
    log("  Converting output projection...")
    container.add("output_w", sd["lm_head.weight"].transpose(0, 1))

    # Layer weights
    n_layers = len(model.model.layers)
    for i in range(n_layers):
        if i % 8 == 0:
            log(f"  Converting layer {i}/{n_layers}...")

        prefix = f"model.layers.{i}."

        # Attention norm
        atn_norm_w = get_norm_weight(model, i, 'input')
        container.add(f"{i}_atn_norm_w", convert_norm(atn_norm_w))

        # FFN norm
        ffn_norm_w = get_norm_weight(model, i, 'post')
        container.add(f"{i}_ffn_norm_w", convert_norm(ffn_norm_w))

        # Attention weights
        container.add(f"{i}_wq", convert(sd[prefix + "self_attn.q_proj.weight"], DIM, DIM))
        container.add(f"{i}_wk", convert(sd[prefix + "self_attn.k_proj.weight"], DIM, DIM))
        container.add(f"{i}_wv", convert(sd[prefix + "self_attn.v_proj.weight"], DIM, DIM))
        container.add(f"{i}_wo", convert(sd[prefix + "self_attn.o_proj.weight"], DIM, DIM))

        # FFN weights
        container.add(f"{i}_w1", convert(sd[prefix + "mlp.gate_proj.weight"], DIM, HIDDEN_DIM))
        container.add(f"{i}_w2", convert(sd[prefix + "mlp.down_proj.weight"], HIDDEN_DIM, DIM))
        container.add(f"{i}_w3", convert(sd[prefix + "mlp.up_proj.weight"], DIM, HIDDEN_DIM))

    # Save prefixed tokens as metadata if provided
    if prefixed_tokens is not None:
        container.add("prefixed_tokens", torch.tensor(prefixed_tokens, dtype=torch.long))

    # Save as TorchScript
    log(f"Saving TorchScript model to {output_path}...")
    os.makedirs(os.path.dirname(os.path.expanduser(output_path)), exist_ok=True)
    torch.jit.script(container).save(os.path.expanduser(output_path))
    log("Done!")


def main():
    parser = argparse.ArgumentParser(description="Rotate and convert LLaMA model for HELLM")

    # Model settings
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to HuggingFace LLaMA model")
    parser.add_argument("--model_name", type=str, default=None,
                        help="Model name for family detection (e.g., 'Llama-2-7b-hf')")
    parser.add_argument("--output_path", type=str, default="~/llama/llama-2-7b.pth",
                        help="Output path for TorchScript model")

    # Rotation settings
    parser.add_argument("--rotate_mode", type=str, default="hadamard",
                        choices=["hadamard", "random"],
                        help="Rotation mode")
    parser.add_argument("--no_rotation", action="store_true",
                        help="Skip rotation (just convert)")

    # Prefix token settings
    parser.add_argument("--compute_prefix", action="store_true",
                        help="Compute prefix tokens from calibration data")
    parser.add_argument("--outlier_threshold", type=int, default=32,
                        help="Outlier threshold for prefix token detection")
    parser.add_argument("--activation_type", type=str, default="ckks",
                        choices=["down_proj", "hidden_state", "swish", "q_k_up_gate", "all", "ckks"],
                        help="Activation type for outlier detection (ckks targets exp/invsqrt/silu)")
    parser.add_argument("--calib_dataset", type=str, default="wikitext2",
                        choices=["wikitext2", "c4", "pile"],
                        help="Calibration dataset for prefix computation")
    parser.add_argument("--calib_size", type=int, default=64,
                        help="Number of calibration samples")

    # Other settings
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--cache_dir", type=str, default="./cache",
                        help="Cache directory")

    args = parser.parse_args()

    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    # Create cache directory
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.model_path}...")
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False,
                                               legacy=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        config=config,
        device_map='cpu',
        torch_dtype=torch.float16,
        trust_remote_code=True
    )

    # Compute prefix tokens if requested
    prefixed_tokens = None
    if args.compute_prefix:
        print("Computing prefix tokens...")

        # Move model to GPU for prefix computation
        model = model.cuda()

        # Load calibration data
        cal_dataloader, _ = get_loaders(
            args.calib_dataset,
            tokenizer,
            train_size=args.calib_size,
            val_size=0,
            seed=args.seed,
            seqlen=512,
        )

        # Get prefix tokens
        # Extract model name for family detection (e.g., "Llama-2-7b-hf")
        if args.model_name:
            model_name = args.model_name
        else:
            model_name = args.model_path.split('/')[-1]
            # Handle snapshot paths like "01c7f73d771dfac7d292323805ebc428287df4f9"
            if not any(x in model_name.lower() for x in ['llama', 'qwen', 'mistral', 'gemma']):
                # Try parent directory for HF cache format
                parts = args.model_path.split('/')
                for part in parts:
                    if 'models--' in part:
                        # Handle HF cache format like "models--meta-llama--Llama-2-7b-hf"
                        # Extract the actual model name (last part after --)
                        model_name = part.split('--')[-1]
                        break
                    elif any(x in part.lower() for x in ['llama', 'qwen', 'mistral', 'gemma']):
                        model_name = part
                        break
        print(f"Detected model name: {model_name}")
        print(f"Outlier detection: activation_type={args.activation_type}, threshold={args.outlier_threshold}")
        prefixed_tokens = get_prefixed_tokens(
            cal_dataloader, model, tokenizer, model_name,
            outlier_threshold=args.outlier_threshold,
            activation_type=args.activation_type
        )

        print(f"Found {len(prefixed_tokens)} prefix tokens: {prefixed_tokens}")
        print(f"Token text: {tokenizer.decode(prefixed_tokens)}")

        # Move model back to CPU for rotation
        model = model.cpu()
        torch.cuda.empty_cache()

    # Apply rotation
    if not args.no_rotation:
        print(f"Applying {args.rotate_mode} rotation...")

        # Fuse layer norms into adjacent linear layers
        print("  Fusing layer norms...")
        rotation_utils.fuse_layer_norms(model)

        # Apply rotation
        print("  Rotating model...")
        rotation_utils.rotate_model(model, rotate_mode=args.rotate_mode, online=False)

        # Convert to half precision
        model.half()
        print("  Rotation complete!")

    # Convert to HELLM format
    convert_hf_to_hellm(model, args.output_path, prefixed_tokens)

    print(f"\nModel saved to: {os.path.expanduser(args.output_path)}")
    print("\nTo use with HELLM, set:")
    print(f"  export HELLM_PTH_PATH={os.path.expanduser(args.output_path)}")


if __name__ == "__main__":
    main()
