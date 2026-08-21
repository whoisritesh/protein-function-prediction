import gzip
import csv
import re

dat_path = "data/raw/uniprot_sprot.dat.gz"
fasta_path = "data/processed/swissprot_cleaned.fasta"
out_tsv = "data/processed/swissprot_annotated.tsv"
out_fasta = "data/processed/swissprot_final.fasta"

print("Parsing EC numbers from " + dat_path + "...")
acc_to_ec = {}

with gzip.open(dat_path, "rt", encoding="utf-8", errors="ignore") as f_dat:
    cur_accs = []
    cur_ec = "None"
    
    for line in f_dat:
        if line.startswith("AC   "):
            # AC line: AC   P12345; Q9XYZ0;
            accs = [x.strip() for x in line[5:].replace(";", " ").split() if x.strip()]
            cur_accs.extend(accs)
        elif line.startswith("DE   ") and "EC=" in line:
            m = re.search(r"EC=([\d\.\-]+)", line)
            if m and cur_ec == "None":
                cur_ec = m.group(1).rstrip(";")
        elif line.startswith("//"):
            if cur_accs and cur_ec != "None":
                for a in cur_accs:
                    acc_to_ec[a] = cur_ec
            cur_accs = []
            cur_ec = "None"

print(f"Extracted {len(acc_to_ec)} accessions with validated EC annotations.")

print("Mapping onto cleaned FASTA...")
total = 0
annotated_count = 0

with open(fasta_path, "r", encoding="utf-8") as f_fa,      open(out_tsv, "w", newline="", encoding="utf-8") as f_tsv,      open(out_fasta, "w", encoding="utf-8") as f_out_fa:

    writer = csv.writer(f_tsv, delimiter="\t")
    writer.writerow(["id", "ec_number", "length", "sequence"])

    cur_header = ""
    cur_seq = []

    def save_record(header, seq_list):
        global total, annotated_count
        seq = "".join(seq_list).strip()
        if not seq:
            return
        # Header is >ACC|...
        acc = header.lstrip(">").split("|")[0].strip()
        ec = acc_to_ec.get(acc, "None")
        if ec != "None":
            annotated_count += 1
        total += 1
        writer.writerow([acc, ec, len(seq), seq])
        f_out_fa.write(f">{acc}|EC={ec}\n{seq}\n")

    for line in f_fa:
        line = line.strip()
        if line.startswith(">"):
            if cur_header:
                save_record(cur_header, cur_seq)
            cur_header = line
            cur_seq = []
        else:
            cur_seq.append(line)

    if cur_header:
        save_record(cur_header, cur_seq)

print(f"\nExtraction Complete!")
print(f"Total proteins: {total}")
print(f"Proteins with validated EC numbers: {annotated_count} ({annotated_count/total*100:.1f}%)")
print(f"Saved: {out_tsv} and {out_fasta}")
