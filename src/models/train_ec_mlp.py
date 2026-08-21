import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Training on device: {device}")

print("Loading embeddings & labels...")
X_train_raw = np.load("embeddings/esm2/train_embeddings.npy")
X_test_raw = np.load("embeddings/esm2/test_embeddings.npy")

train_labels_raw = []
with open("embeddings/esm2/train_meta.tsv", "r") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        train_labels_raw.append(row["ec_number"])

test_labels_raw = []
with open("embeddings/esm2/test_meta.tsv", "r") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        test_labels_raw.append(row["ec_number"])

# Build class vocabulary for Full EC
unique_ecs = sorted(list(set([ec for ec in train_labels_raw if ec != "None"])))
ec_to_idx = {ec: idx for idx, ec in enumerate(unique_ecs)}
num_classes = len(unique_ecs)
print(f"Total unique full EC classes in training set: {num_classes}")

# Filter training set to annotated enzymes
train_mask = [i for i, ec in enumerate(train_labels_raw) if ec in ec_to_idx]
X_train = torch.tensor(X_train_raw[train_mask], dtype=torch.float32)
y_train = torch.tensor([ec_to_idx[train_labels_raw[i]] for i in train_mask], dtype=torch.long)

# Filter test set
test_mask = [i for i, ec in enumerate(test_labels_raw) if ec != "None"]
test_true_ecs = [test_labels_raw[i] for i in test_mask]
X_test = torch.tensor(X_test_raw[test_mask], dtype=torch.float32)

print(f"Enzyme Train Set: {len(X_train)} | Annotated Test Set: {len(X_test)}")

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=512, shuffle=True)

# Architecture: Deep Residual MLP Functional Head
class ProteinFunctionalHead(nn.Module):
    def __init__(self, in_dim=480, hidden_dim=1024, num_classes=num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes)
        )
    def forward(self, x):
        return self.net(x)

model = ProteinFunctionalHead().to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

print("\n--- Training ESM-2 Supervised Functional Head ---")
for epoch in range(1, 16):
    model.train()
    total_loss = 0.0
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        out = model(bx)
        loss = criterion(out, by)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(bx)
    scheduler.step()
    print(f"Epoch {epoch:02d}/15 | Train Loss: {total_loss / len(X_train):.4f}")

# Evaluation on Test Split
model.eval()
test_loader = DataLoader(TensorDataset(X_test), batch_size=1024, shuffle=False)
all_preds = []

with torch.no_grad():
    for (bx,) in test_loader:
        bx = bx.to(device)
        logits = model(bx)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds)

exact_match = 0
ec_l1_match = 0
total_annotated = len(test_true_ecs)

for pred_idx, true_ec in zip(all_preds, test_true_ecs):
    pred_ec = unique_ecs[pred_idx]
    if pred_ec == true_ec:
        exact_match += 1
    if pred_ec.split(".")[0] == true_ec.split(".")[0]:
        ec_l1_match += 1

print("\n" + "="*70)
print("   SUPERVISED ESM-2 FUNCTIONAL HEAD VS MMSEQS2 BASELINE")
print("="*70)
print(f"Total Evaluated Test Enzymes   : {total_annotated}")
print(f"ESM-2 MLP EC Level 1 Top-1 Acc : {ec_l1_match / total_annotated * 100:.2f}%  (MMseqs2: 82.62%)")
print(f"ESM-2 MLP Full EC Top-1 Acc    : {exact_match / total_annotated * 100:.2f}%  (MMseqs2: 63.03%)")
print("="*70)
