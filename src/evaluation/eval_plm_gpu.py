import os
import csv
import torch
import numpy as np
from tqdm import tqdm

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Running evaluation on {device}...")

print("Loading embeddings...")
X_train = np.load("embeddings/esm2/train_embeddings.npy")
X_test = np.load("embeddings/esm2/test_embeddings.npy")

print("Transferring tensors to GPU & L2 normalizing...")
X_train_t = torch.from_numpy(X_train).to(device, dtype=torch.float32)
X_test_t = torch.from_numpy(X_test).to(device, dtype=torch.float32)

# L2 normalization for cosine similarity
X_train_t = torch.nn.functional.normalize(X_train_t, p=2, dim=1)
X_test_t = torch.nn.functional.normalize(X_test_t, p=2, dim=1)

print("Loading metadata annotations...")
train_meta = []
with open("embeddings/esm2/train_meta.tsv", "r", encoding="utf-8") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        train_meta.append(row["ec_number"])

test_meta = []
with open("embeddings/esm2/test_meta.tsv", "r", encoding="utf-8") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        test_meta.append(row["ec_number"])

# Query in chunks to fit VRAM
batch_size = 2048
top1_indices = []

print("Performing batched Cosine Similarity search on GPU...")
with torch.no_grad():
    for i in tqdm(range(0, len(X_test_t), batch_size), desc="Querying"):
        batch = X_test_t[i:i + batch_size]
        # Cosine similarity matrix: (B, D) @ (D, N) -> (B, N)
        sims = torch.matmul(batch, X_train_t.T)
        best_match = torch.argmax(sims, dim=1).cpu().numpy()
        top1_indices.extend(best_match)

# Metrics calculation
total_annotated = 0
exact_match = 0
ec_l1_match = 0
no_useful_hit = 0

for i, true_ec in enumerate(test_meta):
    if true_ec == "None":
        continue
    total_annotated += 1
    
    pred_ec = train_meta[top1_indices[i]]
    
    if pred_ec == "None":
        no_useful_hit += 1
        continue
        
    if pred_ec == true_ec:
        exact_match += 1
    if pred_ec.split(".")[0] == true_ec.split(".")[0]:
        ec_l1_match += 1

print("\n" + "=" * 68)
print("     BENCHMARK COMPARISON: MMseqs2 vs ESM-2 (<30% SEQ IDENTITY)")
print("=" * 68)
print(f"Total Evaluated Test Enzymes   : {total_annotated}")
print(f"ESM-2 Failed Transfer (No Hit) : {no_useful_hit} ({no_useful_hit / total_annotated * 100:.2f}%)")
print(f"ESM-2 EC Level 1 Top-1 Acc     : {ec_l1_match / total_annotated * 100:.2f}%  (MMseqs2 Baseline: 82.62%)")
print(f"ESM-2 Full EC Exact Top-1 Acc  : {exact_match / total_annotated * 100:.2f}%  (MMseqs2 Baseline: 63.03%)")
print("=" * 68)
