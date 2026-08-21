import csv

print("Loading test split ground-truth...")
test_truth = {}
ec_count = 0

with open("data/splits/test.tsv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        pid = row["id"].strip()
        ec = row["ec_number"].strip()
        test_truth[pid] = ec
        if ec != "None" and ec != "":
            ec_count += 1

print(f"Total test proteins: {len(test_truth)}")
print(f"Annotated enzymes in test set: {ec_count}")

print("Parsing MMseqs2 alignment results...")
top_hits = {}
with open("results/baseline/mmseqs_test_vs_train.m8", "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) < 11:
            continue
        
        # Query header format: PID|EC=... or just PID
        q_raw = parts[0]
        q_id = q_raw.split("|")[0].strip()
        
        t_raw = parts[1]
        t_id = t_raw.split("|")[0].strip()
        
        # Extract EC from target header
        if "EC=" in t_raw:
            t_ec = t_raw.split("EC=")[1].split("|")[0].strip()
        else:
            t_ec = "None"

        fident = float(parts[2])
        evalue = float(parts[10])

        if q_id not in top_hits:
            top_hits[q_id] = {
                "target_id": t_id,
                "pred_ec": t_ec,
                "fident": fident,
                "evalue": evalue
            }

# Compute performance across all enzymes
hits_with_ec = 0
exact_match = 0
ec_l1_match = 0

for q_id, true_ec in test_truth.items():
    if true_ec in ("None", ""):
        continue

    if q_id in top_hits:
        pred_ec = top_hits[q_id]["pred_ec"]
        if pred_ec not in ("None", ""):
            hits_with_ec += 1
            if pred_ec == true_ec:
                exact_match += 1
            if pred_ec.split(".")[0] == true_ec.split(".")[0]:
                ec_l1_match += 1

print("\n" + "="*58)
print("   CONVENTIONAL HOMOLOGY BASELINE RESULTS (MMseqs2)")
print("   (Evaluated on Test Set with <30% Sequence Identity)")
print("="*58)
print(f"Total Annotated Test Enzymes   : {ec_count}")
print(f"Homology Hits Transferring EC  : {hits_with_ec} ({hits_with_ec/max(ec_count,1)*100:.2f}%)")
print(f"No Useful EC Hit Transferred   : {ec_count - hits_with_ec} ({(ec_count - hits_with_ec)/max(ec_count,1)*100:.2f}%)")
print(f"EC Level 1 Top-1 Accuracy     : {ec_l1_match/max(ec_count,1)*100:.2f}%")
print(f"Full EC Exact Top-1 Accuracy   : {exact_match/max(ec_count,1)*100:.2f}%")
print("="*58)
