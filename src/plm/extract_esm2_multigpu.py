import os
import sys
import csv
import torch
import torch.multiprocessing as mp
import numpy as np
from tqdm import tqdm
import esm

def worker(gpu_id, world_size, records, split, out_dir):
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    
    print(f"[GPU {gpu_id}] Loading ESM-2 model (esm2_t12_35M_UR50D)...")
    model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
    model = model.eval().to(device)
    batch_converter = alphabet.get_batch_converter()
    repr_layer = 12

    # Chunk data for this worker
    chunk = records[gpu_id::world_size]
    batch_size = 128
    
    embeddings = []
    metadata = []

    with torch.no_grad():
        for i in tqdm(range(0, len(chunk), batch_size), desc=f"GPU {gpu_id} [{split}]", position=gpu_id):
            batch_items = chunk[i:i + batch_size]
            batch_data = [(item[0], item[2]) for item in batch_items]
            
            _, _, batch_tokens = batch_converter(batch_data)
            batch_tokens = batch_tokens.to(device)

            with torch.cuda.amp.autocast(dtype=torch.float16):
                results = model(batch_tokens, repr_layers=[repr_layer], return_contacts=False)
                token_reps = results["representations"][repr_layer]

            for j, (pid, ec, seq) in enumerate(batch_items):
                seq_len = len(seq)
                mean_rep = token_reps[j, 1:seq_len + 1].mean(0).cpu().to(torch.float32).numpy()
                embeddings.append(mean_rep)
                metadata.append((pid, ec, seq_len))

    # Save worker shard
    np.save(f"{out_dir}/{split}_emb_gpu{gpu_id}.npy", np.array(embeddings, dtype=np.float32))
    with open(f"{out_dir}/{split}_meta_gpu{gpu_id}.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerows(metadata)

def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    tsv_path = f"data/splits/{split}.tsv"
    out_dir = "embeddings/esm2"
    os.makedirs(out_dir, exist_ok=True)

    print(f"Reading {tsv_path}...")
    records = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            records.append((row["id"], row["ec_number"], row["sequence"]))

    world_size = min(2, torch.cuda.device_count())
    print(f"Starting extraction for {len(records)} sequences across {world_size} GPUs...")

    mp.spawn(worker, args=(world_size, records, split, out_dir), nprocs=world_size, join=True)

    # Merge shards
    print("Merging GPU shards...")
    merged_embs = []
    merged_meta = []
    
    # Interleave back the round-robin order
    shards_embs = [np.load(f"{out_dir}/{split}_emb_gpu{g}.npy") for g in range(world_size)]
    shards_meta = []
    for g in range(world_size):
        with open(f"{out_dir}/{split}_meta_gpu{g}.tsv", "r", encoding="utf-8") as f:
            shards_meta.append([row for row in csv.reader(f, delimiter="\t")])

    for i in range(len(records)):
        g = i % world_size
        idx = i // world_size
        merged_embs.append(shards_embs[g][idx])
        merged_meta.append(shards_meta[g][idx])

    merged_embs = np.array(merged_embs, dtype=np.float32)
    np.save(f"{out_dir}/{split}_embeddings.npy", merged_embs)

    with open(f"{out_dir}/{split}_meta.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "ec_number", "length"])
        w.writerows(merged_meta)

    # Cleanup temporary shards
    for g in range(world_size):
        os.remove(f"{out_dir}/{split}_emb_gpu{g}.npy")
        os.remove(f"{out_dir}/{split}_meta_gpu{g}.tsv")

    print(f"Extraction complete for {split}! Output shape: {merged_embs.shape}")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
