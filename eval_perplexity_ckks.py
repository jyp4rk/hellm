"""
CKKS Precision Simulation for LLM Inference

This script evaluates LLM perplexity under CKKS homomorphic encryption simulation,
with integrated analysis of:
1. Softmax attention sink patterns (pre-softmax input ranges)
2. RMSNorm input variance ranges
3. Noise injection effects on model accuracy

These analyses help understand how CKKS precision constraints affect different
components of the transformer architecture.
"""

import random
import numpy as np
import torch
from pathlib import Path
from transformers import AutoTokenizer, LlamaConfig
from train_utils.modeling_llama_CKKS import LlamaForCausalLMCKKS
from eval_utils.modeling_llama import LlamaForCausalLM
from utils.data_utils import test_ppl, get_loaders
from utils.stat_utils import get_prefixed_tokens
from utils.train_utils import create_logger
import utils.rotation_utils as rotation_utils
import utils.model_utils as model_utils
from utils.ckks_utils import inject_noise_model
from utils.attribute_noise_injector import (
    NoiseConfig,
    NoiseType,
    LinearLayerNoiseConfig,
)
from utils.attribute_noise_injector import noise_injector
from accelerate import infer_auto_device_map, dispatch_model

# Import analysis utilities
from utils.sink_utils import run_complete_sink_analysis
from utils.rmsnorm_utils import run_complete_rmsnorm_analysis


def run_softmax_sink_analysis(
    model,
    input_ids: torch.Tensor,
    prefix_length: int,
    output_dir: Path,
    prefixed_key_values=None,
    logger=None,
):
    """
    Run softmax attention sink analysis.

    Analyzes pre-softmax attention logits to understand:
    - Maximum/minimum input ranges to softmax
    - How prefix tokens affect attention patterns
    - Layer-wise attention sink behavior

    This is critical for CKKS because:
    - Large softmax inputs require more precision
    - Polynomial approximation of exp(x) has limited valid range

    Args:
        model: The transformer model
        input_ids: Input token IDs for analysis
        prefix_length: Number of prefix tokens
        output_dir: Directory to save analysis results
        prefixed_key_values: Optional pre-computed KV cache from prefix
        logger: Logger instance

    Returns:
        Dictionary containing analysis results with global statistics
    """
    if logger:
        logger.info("=" * 60)
        logger.info("SOFTMAX ATTENTION SINK ANALYSIS")
        logger.info("=" * 60)
        logger.info(f"Analyzing softmax input ranges for CKKS compatibility...")
        logger.info(f"Prefix length: {prefix_length}")

    sink_output_dir = output_dir / "softmax_sink"
    sink_output_dir.mkdir(parents=True, exist_ok=True)

    analysis_results = run_complete_sink_analysis(
        model=model,
        input_ids=input_ids,
        prefix_length=prefix_length,
        output_dir=sink_output_dir,
        past_key_values=prefixed_key_values,
        use_pre_softmax=True,  # Critical: get pre-softmax logits for CKKS analysis
    )

    if logger and 'global_stats' in analysis_results:
        stats = analysis_results['global_stats']
        logger.info(f"\nSoftmax Input Range Summary:")
        if 'global_max_all_positions' in stats:
            logger.info(f"  Global maximum (all positions): {stats['global_max_all_positions']:.3f}")
        if 'global_min_all_positions' in stats:
            logger.info(f"  Global minimum (all positions): {stats['global_min_all_positions']:.3f}")
        if 'global_prefix_max' in stats:
            logger.info(f"  Prefix region max: {stats['global_prefix_max']:.3f}")
        if 'global_postfix_max' in stats:
            logger.info(f"  Post-prefix region max: {stats['global_postfix_max']:.3f}")

        # Calculate required bits for softmax input range
        if 'global_max_all_positions' in stats and 'global_min_all_positions' in stats:
            range_val = stats['global_max_all_positions'] - stats['global_min_all_positions']
            if range_val > 0:
                required_bits = int(np.ceil(np.log2(range_val + 1))) + 1  # +1 for sign
                logger.info(f"  Estimated bits needed for range: ~{required_bits} bits")

    if logger:
        logger.info(f"Softmax sink analysis saved to: {sink_output_dir}")

    return analysis_results


def run_rmsnorm_range_analysis(
    model,
    input_ids: torch.Tensor,
    output_dir: Path,
    prefixed_key_values=None,
    logger=None,
):
    """
    Run RMSNorm input variance range analysis.

    Analyzes the variance term in RMSNorm: variance = (1/d) * sum(x_i^2)

    This is critical for CKKS because:
    - RMSNorm requires computing 1/sqrt(variance)
    - Polynomial approximation of 1/sqrt(x) has limited valid range
    - Understanding variance bounds helps set CKKS precision parameters

    Args:
        model: The transformer model
        input_ids: Input token IDs for analysis
        output_dir: Directory to save analysis results
        prefixed_key_values: Optional pre-computed KV cache from prefix
        logger: Logger instance

    Returns:
        Dictionary containing analysis results with variance statistics
    """
    if logger:
        logger.info("=" * 60)
        logger.info("RMSNORM INPUT VARIANCE ANALYSIS")
        logger.info("=" * 60)
        logger.info(f"Analyzing RMSNorm variance ranges for CKKS compatibility...")

    rmsnorm_output_dir = output_dir / "rmsnorm_range"
    rmsnorm_output_dir.mkdir(parents=True, exist_ok=True)

    analysis_results = run_complete_rmsnorm_analysis(
        model=model,
        input_ids=input_ids,
        output_dir=rmsnorm_output_dir,
        past_key_values=prefixed_key_values,
    )

    if logger and 'overall_stats' in analysis_results:
        stats = analysis_results['overall_stats']
        logger.info(f"\nRMSNorm Variance Range Summary:")
        logger.info(f"  Variance maximum: {stats['variance_max']:.6f}")
        logger.info(f"  Variance minimum: {stats['variance_min']:.6f}")
        logger.info(f"  Variance range: {stats['variance_range']:.6f}")

        # Calculate required precision for 1/sqrt(variance)
        if stats['variance_min'] > 0:
            rsqrt_max = 1.0 / np.sqrt(stats['variance_min'])
            rsqrt_min = 1.0 / np.sqrt(stats['variance_max'])
            logger.info(f"  1/sqrt(variance) range: [{rsqrt_min:.4f}, {rsqrt_max:.4f}]")

        if 'pre_attention_stats' in analysis_results:
            pre_stats = analysis_results['pre_attention_stats']
            logger.info(f"\n  Pre-Attention (input_layernorm):")
            logger.info(f"    Variance range: [{pre_stats['variance_min']:.6f}, {pre_stats['variance_max']:.6f}]")

        if 'post_attention_stats' in analysis_results:
            post_stats = analysis_results['post_attention_stats']
            logger.info(f"\n  Post-Attention (post_attention_layernorm):")
            logger.info(f"    Variance range: [{post_stats['variance_min']:.6f}, {post_stats['variance_max']:.6f}]")

    if logger:
        logger.info(f"RMSNorm analysis saved to: {rmsnorm_output_dir}")

    return analysis_results


def compute_ckks_compatibility_report(
    softmax_results: dict,
    rmsnorm_results: dict,
    ckks_params: dict,
    logger=None,
):
    """
    Generate a CKKS compatibility report based on analysis results.

    Args:
        softmax_results: Results from softmax sink analysis
        rmsnorm_results: Results from RMSNorm range analysis
        ckks_params: Dictionary with N, hamming_weight, delta_bitwidth, fractional_bitwidth
        logger: Logger instance

    Returns:
        Dictionary containing compatibility assessment
    """
    report = {
        'ckks_params': ckks_params,
        'softmax_analysis': {},
        'rmsnorm_analysis': {},
        'recommendations': [],
    }

    fractional_bits = ckks_params.get('fractional_bitwidth', 28)
    fixed_point_precision = 2 ** (-fractional_bits)

    if logger:
        logger.info("=" * 60)
        logger.info("CKKS COMPATIBILITY REPORT")
        logger.info("=" * 60)
        logger.info(f"CKKS Parameters:")
        logger.info(f"  N (polynomial degree): 2^{ckks_params.get('N_bitwidth', 16)}")
        logger.info(f"  Hamming weight: {ckks_params.get('hamming_weight', 192)}")
        logger.info(f"  Delta bitwidth: {ckks_params.get('delta_bitwidth', 42)}")
        logger.info(f"  Fractional bitwidth: {fractional_bits}")
        logger.info(f"  Fixed-point precision: {fixed_point_precision:.2e}")

    # Analyze softmax compatibility
    if softmax_results and 'global_stats' in softmax_results:
        stats = softmax_results['global_stats']
        softmax_max = stats.get('global_max_all_positions', 0)
        softmax_min = stats.get('global_min_all_positions', 0)
        softmax_range = softmax_max - softmax_min

        report['softmax_analysis'] = {
            'max_input': softmax_max,
            'min_input': softmax_min,
            'range': softmax_range,
        }

        # Check if range fits in fixed-point
        # exp(x) approximation typically valid for |x| < 10-20
        EXP_SAFE_RANGE = 15.0

        if logger:
            logger.info(f"\nSoftmax Compatibility:")
            logger.info(f"  Input range: [{softmax_min:.2f}, {softmax_max:.2f}]")
            logger.info(f"  Safe range for exp() approx: [-{EXP_SAFE_RANGE}, {EXP_SAFE_RANGE}]")

            if abs(softmax_max) > EXP_SAFE_RANGE or abs(softmax_min) > EXP_SAFE_RANGE:
                logger.info(f"  WARNING: Softmax inputs exceed safe polynomial approximation range!")
                report['recommendations'].append(
                    f"Consider scaling attention logits or using higher-degree polynomial for exp()"
                )
            else:
                logger.info(f"  OK: Softmax inputs within polynomial approximation range")

    # Analyze RMSNorm compatibility
    if rmsnorm_results and 'overall_stats' in rmsnorm_results:
        stats = rmsnorm_results['overall_stats']
        var_max = stats.get('variance_max', 1)
        var_min = stats.get('variance_min', 0.01)

        report['rmsnorm_analysis'] = {
            'variance_max': var_max,
            'variance_min': var_min,
            'variance_range': var_max - var_min,
        }

        # 1/sqrt(x) approximation typically requires x > 0.01
        RSQRT_MIN_SAFE = 0.01

        if logger:
            logger.info(f"\nRMSNorm Compatibility:")
            logger.info(f"  Variance range: [{var_min:.6f}, {var_max:.6f}]")
            logger.info(f"  Safe range for 1/sqrt(x) approx: x > {RSQRT_MIN_SAFE}")

            if var_min < RSQRT_MIN_SAFE:
                logger.info(f"  WARNING: Variance minimum {var_min:.6f} may cause 1/sqrt() instability!")
                report['recommendations'].append(
                    f"Consider adding epsilon to RMSNorm variance or clamping minimum"
                )
            else:
                logger.info(f"  OK: Variance within safe 1/sqrt() approximation range")

    # General recommendations
    if logger:
        logger.info(f"\nRecommendations:")
        if not report['recommendations']:
            logger.info("  No critical issues detected with current configuration.")
        else:
            for i, rec in enumerate(report['recommendations'], 1):
                logger.info(f"  {i}. {rec}")

    return report


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="CKKS Precision Simulation with Range Analysis"
    )

    # Model settings
    parser.add_argument(
        "--model_name",
        type=str,
        default="llama-2-7b",
        help="Model name for tokenizer (e.g., 'llama-2-7b')",
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_dir", default="./log/ckks_eval", type=str)
    parser.add_argument("--ppl_seqlen", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=2)

    # Prefix token settings
    parser.add_argument("--outlier_threshold", type=float, default=5.0)
    parser.add_argument("--activation_type", type=str, default="hidden_state")
    parser.add_argument("--calib_samples", type=int, default=64)
    parser.add_argument(
        "--no_prefix", action="store_true",
        help="Run without prefix tokens (baseline analysis)"
    )

    # Rotation settings
    parser.add_argument(
        "--rotation_mode",
        type=str,
        default="identity",
        choices=["identity", "hadamard"],
        help="Rotation matrix type for R1/R2 (identity or hadamard)",
    )

    # Noise injection settings
    parser.add_argument(
        "--rmsnorm_noise_std",
        type=float,
        default=None,
        help="Noise std for RMSNorm layers",
    )
    parser.add_argument(
        "--softmax_noise_std",
        type=float,
        default=None,
        help="Noise std for attention softmax",
    )
    parser.add_argument(
        "--activation_noise_std",
        type=float,
        default=None,
        help="Noise std for SiLU/Swish activations",
    )

    # CKKS parameters
    parser.add_argument(
        "--N_bitwidth",
        type=float,
        default=16,
        help="log2(N) where N is polynomial degree for CKKS",
    )
    parser.add_argument(
        "--hamming_weight",
        type=float,
        default=192,
        help="Hamming weight of secret key for CKKS",
    )
    parser.add_argument(
        "--delta_bitwidth",
        type=float,
        default=42,
        help="Delta (scaling factor) bitwidth for CKKS",
    )

    # Analysis options
    parser.add_argument(
        "--run_softmax_analysis",
        action="store_true",
        help="Run softmax attention sink analysis",
    )
    parser.add_argument(
        "--run_rmsnorm_analysis",
        action="store_true",
        help="Run RMSNorm variance range analysis",
    )
    parser.add_argument(
        "--run_all_analysis",
        action="store_true",
        help="Run all analyses (softmax sink + RMSNorm range)",
    )
    parser.add_argument(
        "--analysis_samples",
        type=int,
        default=1,
        help="Number of samples to use for range analysis",
    )
    parser.add_argument(
        "--skip_ppl",
        action="store_true",
        help="Skip perplexity evaluation (only run analysis)",
    )

    # Hardware settings
    parser.add_argument(
        "--max_memory", type=str, default="40GiB",
        help="The maximum memory of each GPU"
    )

    args = parser.parse_args()

    # Enable all analyses if --run_all_analysis is set
    if args.run_all_analysis:
        args.run_softmax_analysis = True
        args.run_rmsnorm_analysis = True

    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    # Setup logging
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    logger = create_logger(Path(args.output_dir))

    # Load model and tokenizer
    logger.info(f"Loading model from {args.model_path}")
    config = LlamaConfig.from_pretrained(args.model_path)
    model = LlamaForCausalLM.from_pretrained(
        args.model_path,
        config=config,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    if args.rotation_mode == "hadamard":
        model.half()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    # Setup noise injection configurations
    noise_configs = {}

    # RMSNorm noise
    rmsnorm_std = args.rmsnorm_noise_std if args.rmsnorm_noise_std is not None else 0.0
    if rmsnorm_std >= 0:
        noise_configs["rmsnorm"] = NoiseConfig(
            noise_type=NoiseType.GAUSSIAN,
            std=rmsnorm_std,
            injector=noise_injector,
        )
        logger.info(f"RMSNorm noise injection: std={rmsnorm_std}")

    # Softmax noise
    softmax_std = args.softmax_noise_std if args.softmax_noise_std is not None else 0.0
    if softmax_std >= 0:
        noise_configs["softmax"] = NoiseConfig(
            noise_type=NoiseType.GAUSSIAN,
            std=softmax_std,
            injector=noise_injector,
        )
        logger.info(f"Softmax noise injection: std={softmax_std}")

    # Activation (SiLU) noise
    activation_std = args.activation_noise_std if args.activation_noise_std is not None else 0.0
    if activation_std >= 0:
        noise_configs["silu"] = NoiseConfig(
            noise_type=NoiseType.GAUSSIAN,
            std=activation_std,
            injector=noise_injector,
        )
        logger.info(f"Activation noise injection: std={activation_std}")

    # Configure CKKS linear layer noise parameters
    N = 2 ** args.N_bitwidth
    sqrt_Nh = np.sqrt(args.hamming_weight * N)
    log2_sqrt_Nh = int(np.ceil(np.log2(sqrt_Nh)))
    fractional_bitwidth = int(args.delta_bitwidth - log2_sqrt_Nh)

    linear_noise_config = LinearLayerNoiseConfig(
        sqrt_Nh=sqrt_Nh,
        delta_bitwidth=int(args.delta_bitwidth),
        fractional_bitwidth=fractional_bitwidth,
        injector=noise_injector,
    )
    logger.info(
        f"CKKS Linear config: sqrt_Nh={sqrt_Nh:.2f}, delta={int(args.delta_bitwidth)}, frac_bits={fractional_bitwidth}"
    )
    noise_configs["linear"] = linear_noise_config

    model.eval()
    logger.info("Model preprocessing complete")

    # Get calibration data
    logger.info("Loading calibration data...")
    calib_loader, _ = get_loaders(
        "wikitext2",
        tokenizer,
        train_size=args.calib_samples,
        val_size=0,
        seed=args.seed,
        seqlen=args.ppl_seqlen,
    )

    # Get test data for analysis
    test_loader, _ = get_loaders(
        "wikitext2",
        tokenizer,
        train_size=0,
        val_size=50,
        seed=args.seed,
        seqlen=args.ppl_seqlen,
    )

    # Handle prefix tokens
    prefixed_tokens = []
    prefixed_key_values = None
    prefix_length = 0

    if args.no_prefix:
        logger.info("Running in NO PREFIX mode - baseline analysis")
    else:
        # Get prefix tokens
        logger.info("Finding prefix tokens...")
        from utils.prefix_cache import get_cached_prefixed_tokens

        if model.device.type == "cpu":
            original_device = "cpu"
            block_class_name = model.model.layers[0].__class__.__name__
            device_map = infer_auto_device_map(
                model,
                max_memory={i: args.max_memory for i in range(torch.cuda.device_count())},
                no_split_module_classes=[block_class_name],
            )
            model = dispatch_model(model, device_map=device_map)
        else:
            original_device = "cuda"

        prefixed_tokens = get_cached_prefixed_tokens(
            calib_loader,
            model,
            tokenizer,
            args.model_name,
            outlier_threshold=args.outlier_threshold,
            activation_type=args.activation_type,
            cache_file=f"./cache/123.json",
        )

        logger.info(f"Found {len(prefixed_tokens)} prefix tokens: {prefixed_tokens}")
        logger.info(f"Decoded: {tokenizer.decode(prefixed_tokens)}")
        prefix_length = len(prefixed_tokens)

        if original_device == "cpu":
            model = model.cpu()

    # Inject noise into model
    inject_noise_model(model, noise_configs)
    logger.info("Noise injection complete")

    # Dispatch model to GPUs
    block_class_name = model.model.layers[0].__class__.__name__
    device_map = infer_auto_device_map(
        model,
        max_memory={i: args.max_memory for i in range(torch.cuda.device_count())},
        no_split_module_classes=[block_class_name],
    )
    model = dispatch_model(model, device_map=device_map)

    # Generate KV cache from prefix tokens (if using prefix)
    if prefixed_tokens:
        logger.info("Generating KV cache from prefix tokens...")
        input_device = model.model.embed_tokens.weight.device
        prefix_input = torch.tensor([prefixed_tokens], device=input_device)
        with torch.no_grad():
            outputs = model(prefix_input, use_cache=True)
            prefixed_key_values = outputs.past_key_values

    # Get sample batch for analysis
    test_batch = next(iter(test_loader))
    analysis_input_ids = test_batch[0][:args.analysis_samples]
    analysis_input_ids = analysis_input_ids.to(model.model.embed_tokens.weight.device)

    logger.info(f"Analysis input shape: {analysis_input_ids.shape}")

    # Storage for analysis results
    softmax_results = None
    rmsnorm_results = None

    # Run Softmax Sink Analysis
    if args.run_softmax_analysis:
        softmax_results = run_softmax_sink_analysis(
            model=model,
            input_ids=analysis_input_ids,
            prefix_length=prefix_length,
            output_dir=Path(args.output_dir),
            prefixed_key_values=prefixed_key_values,
            logger=logger,
        )

    # Run RMSNorm Range Analysis
    if args.run_rmsnorm_analysis:
        rmsnorm_results = run_rmsnorm_range_analysis(
            model=model,
            input_ids=analysis_input_ids,
            output_dir=Path(args.output_dir),
            prefixed_key_values=prefixed_key_values,
            logger=logger,
        )

    # Generate CKKS compatibility report if any analysis was run
    if softmax_results or rmsnorm_results:
        ckks_params = {
            'N_bitwidth': args.N_bitwidth,
            'hamming_weight': args.hamming_weight,
            'delta_bitwidth': args.delta_bitwidth,
            'fractional_bitwidth': fractional_bitwidth,
        }

        compatibility_report = compute_ckks_compatibility_report(
            softmax_results=softmax_results,
            rmsnorm_results=rmsnorm_results,
            ckks_params=ckks_params,
            logger=logger,
        )

        # Save compatibility report
        import json
        report_path = Path(args.output_dir) / "ckks_compatibility_report.json"

        # Convert to JSON-serializable format
        def convert_to_serializable(obj):
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(i) for i in obj]
            return obj

        with open(report_path, 'w') as f:
            json.dump(convert_to_serializable(compatibility_report), f, indent=2)
        logger.info(f"CKKS compatibility report saved to: {report_path}")

    # Run perplexity evaluation
    if not args.skip_ppl:
        logger.info("=" * 60)
        logger.info("PERPLEXITY EVALUATION")
        logger.info("=" * 60)

        datasets = ["wikitext2"]

        # Test with prefix KV cache
        logger.info("Testing perplexity with CKKS noise simulation...")
        ppl_results = test_ppl(args, model, tokenizer, prefixed_key_values, datasets)

        for dataset in ppl_results:
            logger.info(f"{dataset} perplexity: {ppl_results[dataset]:.2f}")

    # Final summary
    logger.info("=" * 60)
    logger.info("EVALUATION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Results saved to: {args.output_dir}")

    if args.run_softmax_analysis:
        logger.info(f"  - Softmax sink analysis: {args.output_dir}/softmax_sink/")
    if args.run_rmsnorm_analysis:
        logger.info(f"  - RMSNorm range analysis: {args.output_dir}/rmsnorm_range/")
    if softmax_results or rmsnorm_results:
        logger.info(f"  - CKKS compatibility report: {args.output_dir}/ckks_compatibility_report.json")


if __name__ == "__main__":
    main()
