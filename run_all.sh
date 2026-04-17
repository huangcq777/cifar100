#!/bin/bash
# Run all experiments for CIFAR-100 classification project

set -e  # Exit on error

# Configuration
EPOCHS=100
BATCH_SIZE=128

echo "=========================================="
echo "CIFAR-100 Experiment Runner"
echo "=========================================="
echo "Epochs: $EPOCHS"
echo "Batch Size: $BATCH_SIZE"
echo "=========================================="
echo ""

# Function to run experiment
run_exp() {
    local model=$1
    local lr=$2
    local optimizer=$3
    local extra_args=$4
    local name="${model}_${optimizer}_lr${lr}"

    echo "=========================================="
    echo "Running: $name"
    echo "=========================================="
    python main.py \
        --model "$model" \
        --lr "$lr" \
        --optimizer "$optimizer" \
        --batch-size "$BATCH_SIZE" \
        --epochs "$EPOCHS" \
        --name "$name" \
        $extra_args
    echo "✓ Completed: $name"
    echo ""
}

# =============================================================================
# 1. Baseline Models (3 experiments)
# =============================================================================
echo "========== 1. BASELINE MODELS =========="

run_exp "mlp" "0.001" "sgd" ""
run_exp "cnn" "0.001" "sgd" ""
run_exp "lstm" "0.001" "sgd" "--rnn-mode row"

# =============================================================================
# 2. Learning Rate Ablation (9 experiments)
# =============================================================================
echo "========== 2. LEARNING RATE ABLATION =========="

# MLP
run_exp "mlp" "0.0001" "sgd" ""
run_exp "mlp" "0.01" "sgd" ""

# CNN
run_exp "cnn" "0.0001" "sgd" ""
run_exp "cnn" "0.01" "sgd" ""

# LSTM
run_exp "lstm" "0.0001" "sgd" "--rnn-mode row"
run_exp "lstm" "0.01" "sgd" "--rnn-mode row"

# =============================================================================
# 3. Optimizer Comparison (3 experiments)
# =============================================================================
echo "========== 3. OPTIMIZER COMPARISON =========="

run_exp "mlp" "0.001" "adam" ""
run_exp "cnn" "0.001" "adam" ""
run_exp "lstm" "0.001" "adam" "--rnn-mode row"

# =============================================================================
# 4. RNN Variants (5 experiments)
# =============================================================================
echo "========== 4. RNN VARIANTS =========="

run_exp "lstm" "0.001" "sgd" "--rnn-mode col"
run_exp "gru" "0.001" "sgd" "--rnn-mode row"
run_exp "rnn" "0.001" "sgd" "--rnn-mode row"

echo "=========================================="
echo "All experiments completed!"
echo "=========================================="

# Generate comparison plots
echo ""
echo "Generating comparison plots..."
python visualize.py --all --output figures

echo ""
echo "Results saved to:"
echo "  - Models: checkpoint/"
echo "  - Histories: runs/"
echo "  - Figures: figures/"
