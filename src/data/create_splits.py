import csv
import random
from collections import defaultdict

random.seed(42)

clusters_file = "data/clustering/clusters_30.tsv"
tsv_file = "data/processed/swissprot_cleaned.tsv"

print("Loading cluster assignments...")
cluster_to_members = defaultdict(list)

# Format of clusters_30.tsv: rep_id \t member_id
with open(clusters_file, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            rep, member = parts[0].split("|")[0], parts[1].split("|")[0]
            cluster_to_members[rep].append(member)

cluster_ids = list(cluster_to_members.keys())
random.shuffle(cluster_ids)

total_clusters = len(cluster_ids)
train_end = int(0.70 * total_clusters)
val_end = int(0.85 * total_clusters)

train_clusters = set(cluster_ids[:train_end])
val_clusters = set(cluster_ids[train_end:val_end])
test_clusters = set(cluster_ids[val_end:])

train_members, val_members, test_members = set(), set(), set()
for c in train_clusters:
    train_members.update(cluster_to_members[c])
for c in val_clusters:
    val_members.update(cluster_to_members[c])
for c in test_clusters:
    test_members.update(cluster_to_members[c])

print(f"Total clusters: {total_clusters}")
print(f"Train clusters: {len(train_clusters)} ({len(train_members)} proteins)")
print(f"Val clusters:   {len(val_clusters)} ({len(val_members)} proteins)")
print(f"Test clusters:  {len(test_clusters)} ({len(test_members)} proteins)")

# Split the metadata and save TSVs
print("\nWriting split files...")
with open(tsv_file, "r", encoding="utf-8") as f_in, \
     open("data/splits/train.tsv", "w", newline="", encoding="utf-8") as f_train, \
     open("data/splits/val.tsv", "w", newline="", encoding="utf-8") as f_val, \
     open("data/splits/test.tsv", "w", newline="", encoding="utf-8") as f_test:

    reader = csv.DictReader(f_in, delimiter="\t")
    fieldnames = reader.fieldnames

    w_train = csv.DictWriter(f_train, fieldnames=fieldnames, delimiter="\t")
    w_val = csv.DictWriter(f_val, fieldnames=fieldnames, delimiter="\t")
    w_test = csv.DictWriter(f_test, fieldnames=fieldnames, delimiter="\t")

    w_train.writeheader()
    w_val.writeheader()
    w_test.writeheader()

    for row in reader:
        pid = row["id"]
        if pid in train_members:
            w_train.writerow(row)
        elif pid in val_members:
            w_val.writerow(row)
        elif pid in test_members:
            w_test.writerow(row)

print("Split creation complete! Files saved in data/splits/")
