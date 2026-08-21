import numpy as np
import csv
from sklearn.neighbors import NearestNeighbors

print("Loading ESM-2 embeddings and metadata...")
X_train = np.load("embeddings/esm2/train_embeddings.npy")
X_test = np.load("embeddings/esm2/test_embeddings.npy")

# L2 normalize embeddings for cosine similarity
print("L2 normalizing embedding vectors...")
X_train = X_train / np.linalg.norm(X_train, axis=1, keepdims=True)
X_test = X_test / np.linalg.norm(X_test, axis=1, keepdims=True)

train_meta = []
with open("embeddings/esm2/train_meta.tsv", "r", encoding="utf-8") as f:
    r = csv.DictReader(f, delimiter="\t")
    for row in r:
        train_meta.append(row)

test_meta = []
with open("embeddings/esm2/test_meta.tsv", "r", encoding="utf-8") as f:
    r = csv.DictReader(f, delimiter="\t")
    for row in r:
        test_meta.append(row)

print("Fitting Nearest Neighbors index on training embeddings...")
nn = NearestNeighbors(n_neighbors=1, metric="cosine", n_jobs=-1)
nn.fit(X_train)

print("Querying test set in ESM-2 embedding space...")
distances, indices = nn.kneighbors(X_test)

# Evaluate metrics
total_annotated = 0
exact_match = 0
ec_l1_match = 0

for i, t_row in enumerate(test_meta):
    true_ec = t_row["ec_number"]
    if true_ec == "None":
        continue
    total_annotated += 1

    top1_idx = indices[i][0]
    pred_ec = train_meta[top1_idx]["ec_number"]

    if pred_ec == true_ec:
        exact_match += 1
    if pred_ec != "None" and pred_ec.split(".")[0] == true_ec.split(".")[0]:
        ec_l1_match += 1

print("\n" + "="*65)
print("     BENCHMARK COMPARISON: MMseqs2 vs ESM-2 (<30% SEQ IDENTITY)")
print("="*65)
print(f"Evaluated Annotated Enzymes   : {total_annotated}")
print(f"ESM-2 EC Level 1 Accuracy    : {ec_l1_match / total_annotated * 100:.2f}% (MMseqs2: 82.62%)")
print(f"ESM-2 Full EC Exact Accuracy  : {exact_match / total_annotated * 100:.2f}% (MMseqs2: 63.03%)")
print("="*65)
