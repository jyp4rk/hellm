#!/bin/bash

# Test script for eval_perplexity_ckks.py
# Sweeps bit-precision (fractional bitwidth) from 8 to 12 bits

MODEL_PATH="/data/jypark/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9"
OUTPUT_DIR="./log/ckks_perplexity_tests"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# CKKS parameters
N_BITWIDTH=16        # N = 2^16 = 65536
HAMMING_WEIGHT=192   # Hamming weight h

# Create output directory
mkdir -p ${OUTPUT_DIR}

echo "=========================================="
echo "CKKS Perplexity Evaluation - Bit Precision Sweep"
echo "Timestamp: ${TIMESTAMP}"
echo "N_bitwidth: ${N_BITWIDTH}, Hamming weight: ${HAMMING_WEIGHT}"
echo "=========================================="

# Calculate log2(sqrt(N*h)) for reference
# With N=65536, h=192: sqrt(N*h) ≈ 3547.5, log2 ≈ 12
# So delta_bitwidth = fractional_bits + 12

# Sweep fractional bitwidth from 8 to 12
# This corresponds to delta_bitwidth from 20 to 24
for FRAC_BITS in 8 9 10 11 12; do
    # delta_bitwidth = fractional_bits + log2(sqrt(N*h))
    # With N=65536, h=192: log2(sqrt(N*h)) ≈ 12
    DELTA_BITWIDTH=$((FRAC_BITS + 12))

    echo ""
    echo "=========================================="
    echo "Testing: ${FRAC_BITS}-bit precision (delta_bitwidth=${DELTA_BITWIDTH})"
    echo "=========================================="

    python eval_perplexity_ckks.py \
        --model_path ${MODEL_PATH} \
        --output_dir ${OUTPUT_DIR}/frac${FRAC_BITS}_delta${DELTA_BITWIDTH}_${TIMESTAMP} \
        --ppl_seqlen 2048 \
        --seed 42 \
        --outlier_threshold 9.0 \
        --activation_type hidden_state \
        --calib_samples 16 \
        --rotation_mode hadamard \
        --rmsnorm_noise_std 0.0 \
        --softmax_noise_std 0.0 \
        --activation_noise_std 0.0 \
        --N_bitwidth ${N_BITWIDTH} \
        --hamming_weight ${HAMMING_WEIGHT} \
        --delta_bitwidth ${DELTA_BITWIDTH}

    echo "Completed: ${FRAC_BITS}-bit precision test"
done

echo ""
echo "=========================================="
echo "All precision sweep tests completed!"
echo "Results saved to: ${OUTPUT_DIR}"
echo "=========================================="

# Generate summary report
echo ""
echo "Generating summary report..."

SUMMARY_FILE="${OUTPUT_DIR}/summary_${TIMESTAMP}.txt"
echo "Bit Precision Sweep Summary (${TIMESTAMP})" > ${SUMMARY_FILE}
echo "==========================================" >> ${SUMMARY_FILE}
echo "N_bitwidth: ${N_BITWIDTH}, Hamming weight: ${HAMMING_WEIGHT}" >> ${SUMMARY_FILE}
echo "" >> ${SUMMARY_FILE}

for FRAC_BITS in 8 9 10 11 12; do
    DELTA_BITWIDTH=$((FRAC_BITS + 12))
    TEST_DIR="${OUTPUT_DIR}/frac${FRAC_BITS}_delta${DELTA_BITWIDTH}_${TIMESTAMP}"

    echo "----------------------------------------" >> ${SUMMARY_FILE}
    echo "${FRAC_BITS}-bit precision (delta=${DELTA_BITWIDTH}):" >> ${SUMMARY_FILE}

    if [ -f "$TEST_DIR/main.log" ]; then
        # Extract perplexity results
        grep -E "wikitext2.*ppl|Final.*perplexity|Perplexity" "$TEST_DIR/main.log" | tail -n 3 >> ${SUMMARY_FILE}
    else
        echo "  (no log file found)" >> ${SUMMARY_FILE}
    fi
done

echo "" >> ${SUMMARY_FILE}
echo "==========================================" >> ${SUMMARY_FILE}

echo "Summary report saved to: ${SUMMARY_FILE}"
cat ${SUMMARY_FILE}
