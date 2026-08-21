import csv
import numpy as np

print("Loading MMseqs2 alignment baseline hits...")
mmseqs_hits = {}
with open("results/baseline/mmseqs_test_vs_train.m8", "r") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) >= 12:
            query = parts[0]
            target = parts[1]
            bits = float(parts[11])
            if query not in mmseqs_hits:
                q_id = query.split("|")[0]
                t_ec = target.split("|")[1].replace("EC=", "").strip()
                mmseqs_hits[q_id] = (t_ec, bits)

print("Loading test metadata...")
test_meta = []
with open("embeddings/esm2/test_meta.tsv", "r") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        if row["ec_number"] != "None":
            test_meta.append((row["id"], row["ec_number"]))

print("Loading PLM model predictions...")
probs_l4 = np.load("results/plm_test_l4_probs.npy")
with open("results/l4_vocab.tsv", "r") as f:
    v_l4 = [line.strip() for line in f]

total_eval = len(test_meta)
exact_hybrid = 0
l1_hybrid = 0
exact_plm_only = 0
exact_mmseqs_only = 0

# Hybrid confidence routing threshold
BIT_THRESHOLD = 50.0

for i, (q_id, true_ec) in enumerate(test_meta):
    # PLM Top-1
    plm_top1_idx = int(np.argmax(probs_l4[i]))
    plm_pred = v_l4[plm_top1_idx]
    plm_conf = float(probs_l4[i][plm_top1_idx])
    
    if plm_pred == true_ec:
        exact_plm_only += 1

    # Alignment Top-1
    hit = mmseqs_hits.get(q_id, None)
    if hit and hit[0] != "None":
        aln_pred, bits = hit[0], hit[1]
        if aln_pred == true_ec:
            exact_mmseqs_only += 1
    else:
        aln_pred, bits = None, 0.0

    # Decision Fusion: Alignment for strong local matches, PLM for twilight/dark proteome
    if bits >= BIT_THRESHOLD and aln_pred is not None:
        final_pred = aln_pred
    else:
        final_pred = plm_pred

    if final_pred == true_ec:
        exact_hybrid += 1
    if final_pred.split(".")[0] == true_ec.split(".")[0]:
        l1_hybrid += 1

print("\n" + "=" * 76)
print("              COMPREHENSIVE BENCHMARK EVALUATION (<30% ID)")
print("=" * 76)
print(f"Total Evaluated Test Enzymes        : {total_eval}")
print(f"MMseqs2 Standalone Top-1 Accuracy   : {exact_mmseqs_only / total_eval * 100:.2f}%")
print(f"ESM-2 Standalone Top-1 Accuracy     : {exact_plm_only / total_eval * 100:.2f}%")
print(f"HYBRID (MMseqs2 + ESM-2) Top-1 Acc  : {exact_hybrid / total_eval * 100:.2f}%")
print(f"HYBRID EC Level 1 Top-1 Acc         : {l1_hybrid / total_eval * 100:.2f}%")
print("=" * 76)
