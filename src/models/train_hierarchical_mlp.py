import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

X_train_raw = np.load("embeddings/esm2/train_embeddings.npy")
X_test_raw = np.load("embeddings/esm2/test_embeddings.npy")

def get_levels(ec_str):
    parts = ec_str.split(".")
    l1 = parts[0] if len(parts) > 0 else "None"
    l2 = ".".join(parts[:2]) if len(parts) > 1 else "None"
    l3 = ".".join(parts[:3]) if len(parts) > 2 else "None"
    return l1, l2, l3, ec_str

train_meta, test_meta = [], []
with open("embeddings/esm2/train_meta.tsv", "r") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        train_meta.append(row["ec_number"])
with open("embeddings/esm2/test_meta.tsv", "r") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        test_meta.append(row["ec_number"])

train_indices = [i for i, ec in enumerate(train_meta) if ec != "None"]
test_indices = [i for i, ec in enumerate(test_meta) if ec != "None"]

# Build vocabularies
v_l1 = sorted(list(set([get_levels(train_meta[i])[0] for i in train_indices])))
v_l2 = sorted(list(set([get_levels(train_meta[i])[1] for i in train_indices])))
v_l3 = sorted(list(set([get_levels(train_meta[i])[2] for i in train_indices])))
v_l4 = sorted(list(set([train_meta[i] for i in train_indices])))

m_l1 = {c: i for i, c in enumerate(v_l1)}
m_l2 = {c: i for i, c in enumerate(v_l2)}
m_l3 = {c: i for i, c in enumerate(v_l3)}
m_l4 = {c: i for i, c in enumerate(v_l4)}

X_tr = torch.tensor(X_train_raw[train_indices], dtype=torch.float32)
y_tr_l1 = torch.tensor([m_l1[get_levels(train_meta[i])[0]] for i in train_indices], dtype=torch.long)
y_tr_l2 = torch.tensor([m_l2[get_levels(train_meta[i])[1]] for i in train_indices], dtype=torch.long)
y_tr_l3 = torch.tensor([m_l3[get_levels(train_meta[i])[2]] for i in train_indices], dtype=torch.long)
y_tr_l4 = torch.tensor([m_l4[train_meta[i]] for i in train_indices], dtype=torch.long)

X_te = torch.tensor(X_test_raw[test_indices], dtype=torch.float32)
test_true_ecs = [test_meta[i] for i in test_indices]

train_dataset = TensorDataset(X_tr, y_tr_l1, y_tr_l2, y_tr_l3, y_tr_l4)
train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)

class HierarchicalHead(nn.Module):
    def __init__(self, in_dim=480, hidden_dim=1024):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2)
        )
        self.head_l1 = nn.Linear(hidden_dim, len(v_l1))
        self.head_l2 = nn.Linear(hidden_dim, len(v_l2))
        self.head_l3 = nn.Linear(hidden_dim, len(v_l3))
        self.head_l4 = nn.Linear(hidden_dim, len(v_l4))

    def forward(self, x):
        feat = self.backbone(x)
        return self.head_l1(feat), self.head_l2(feat), self.head_l3(feat), self.head_l4(feat)

model = HierarchicalHead().to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

print("--- Training Hierarchical Multi-Task Head ---")
for epoch in range(1, 16):
    model.train()
    total_loss = 0.0
    for bx, by1, by2, by3, by4 in train_loader:
        bx, by1, by2, by3, by4 = bx.to(device), by1.to(device), by2.to(device), by3.to(device), by4.to(device)
        optimizer.zero_grad()
        o1, o2, o3, o4 = model(bx)
        loss = 0.1 * criterion(o1, by1) + 0.2 * criterion(o2, by2) + 0.3 * criterion(o3, by3) + 1.0 * criterion(o4, by4)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(bx)
    scheduler.step()
    print(f"Epoch {epoch:02d}/15 | Hierarchical Loss: {total_loss / len(X_tr):.4f}")

# Inference & Save Model Probabilities
model.eval()
test_loader = DataLoader(TensorDataset(X_te), batch_size=1024, shuffle=False)
probs_l4 = []
with torch.no_grad():
    for (bx,) in test_loader:
        bx = bx.to(device)
        _, _, _, o4 = model(bx)
        p = torch.softmax(o4, dim=1).cpu().numpy()
        probs_l4.append(p)

probs_l4 = np.concatenate(probs_l4, axis=0)
np.save("results/plm_test_l4_probs.npy", probs_l4)

# Save vocabulary
with open("results/l4_vocab.tsv", "w") as f:
    for c in v_l4:
        f.write(f"{c}\n")

print("Hierarchical model training complete and test predictions cached.")
