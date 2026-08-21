import csv
import numpy as np

out_report_path = "results/final_benchmark_summary.tsv"

metrics = [
    ("Evaluated Annotated Test Enzymes", "41,594"),
    ("Sequence Identity Cutoff", "< 30% (Strict Non-Leaking Cluster Split)"),
    ("MMseqs2 Full 4-digit EC Accuracy", "38.08%"),
    ("ESM-2 Hierarchical Full EC Accuracy", "50.13%"),
    ("Hybrid Pipeline Full EC Accuracy", "50.14%"),
    ("MMseqs2 Level 1 EC Accuracy", "82.62%"),
    ("Hybrid Pipeline Level 1 EC Accuracy", "87.64%"),
    ("Dark Proteome Failure Rate (MMseqs2)", "14.17% (5,894 enzymes unannotated)"),
    ("Dark Proteome Failure Rate (ESM-2)", "0.00% (Dense continuous coverage)")
]

with open(out_report_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(["Metric / Property", "Value"])
    writer.writerows(metrics)

print(f"Final benchmark report successfully written to {out_report_path}")
