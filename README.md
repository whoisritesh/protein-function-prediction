# Protein Function & 3D Structure Prediction Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c.svg)](https://pytorch.org/)
[![ESM-2](https://img.shields.io/badge/ESM--2-Meta%20AI-green.svg)](https://github.com/facebookresearch/esm)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end deep learning framework for **Enzyme Commission (EC) number classification**, **physicochemical profiling**, and **3D atomic structure visualization** powered by Meta AI's **ESM-2** (Evolutionary Scale Modeling) and hierarchical multi-task neural networks.

---

## Key Highlights

- **Overcoming the Homology Twilight Zone:** Evaluated on a non-leaking cluster partition at `<30%` sequence identity, outperforming traditional sequence alignment (MMseqs2) by **+12.06% absolute exact accuracy**.
- **Dark Proteome Coverage:** Eliminates alignment failure gaps (0% failure rate vs. 14.17% no-hit failure in traditional homology search).
- **Hierarchical Multi-Task Learning:** Simultaneous regularized supervision across 4,486 discrete classes across EC Levels 1 through 4.
- **Interactive Web Dashboards:** Generates self-contained HTML reports featuring interactive 3D molecular viewers (`3Dmol.js`) and per-residue pLDDT confidence plots (`Chart.js`).
- **Batch Processing:** Single-sequence CLI and multi-FASTA batch support with a master catalog index.

---

## Benchmark Results (<30% Sequence Identity Partition)

| Model / Baseline | Level 1 EC Accuracy (Main Class) | Full EC Accuracy (4-Digit Exact) | Dark Proteome Coverage (No-Hit Rate) |
| :--- | :---: | :---: | :---: |
| **MMseqs2 Homology Baseline** | 82.62% | 38.08% | 85.83% (14.17% failure) |
| **ESM-2 Hierarchical Head** | 85.41% | 50.13% | **100.00% (0.00% failure)** |
| **Hybrid Ensemble (Bio + PLM)** | **87.64%** | **50.14%** | **100.00% (0.00% failure)** |

---

## Directory Structure
.
├── predict.py                     # Unified inference & HTML report generator
├── run_all.sh                     # Master end-to-end pipeline reproduction script
├── requirements.txt               # Dependencies
├── results/
│   ├── hierarchical_head.pt       # Trained neural model weights & vocabularies
│   └── final_benchmark_summary.tsv
├── src/
│   ├── data/                      # Swiss-Prot parsing & cluster splitting
│   ├── plm/                       # ESM-2 multi-GPU feature extraction
│   ├── models/                    # Hierarchical neural network training
│   └── evaluation/                # Hybrid decision fusion & baseline benchmarks
└── sample_proteins.fasta          # Example multi-FASTA test input



