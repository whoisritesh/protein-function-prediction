#!/bin/bash
set -e

export PYTHONPATH="$(pwd)/libs:$PYTHONPATH"
NVIDIA_LIB_DIRS=$(find "$(pwd)/libs" -type d -name "lib" | tr '\n' ':')
export LD_LIBRARY_PATH="${NVIDIA_LIB_DIRS}${LD_LIBRARY_PATH}"

echo "=== 1. Running Homology Baseline ==="
./bin/mmseqs easy-search data/splits/test.fasta data/splits/train.fasta results/baseline/mmseqs_test_vs_train.m8 tmp --threads 32

echo "=== 2. Dual-GPU Feature Extraction ==="
python3 src/plm/extract_esm2_multigpu.py test
python3 src/plm/extract_esm2_multigpu.py train

echo "=== 3. Hierarchical Classification Training ==="
python3 src/models/train_hierarchical_mlp.py

echo "=== 4. Hybrid Benchmark Evaluation ==="
python3 src/evaluation/eval_hybrid_pipeline.py
python3 src/evaluation/generate_final_report.py
