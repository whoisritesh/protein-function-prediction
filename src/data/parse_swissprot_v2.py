import gzip
import re
import csv

raw_path = "data/raw/uniprot_sprot.fasta.gz"
out_tsv = "data/processed/swissprot_cleaned.tsv"
out_fasta = "data/processed/swissprot_cleaned.fasta"

valid_aas = set("ACDEFGHIKLMNPQRSTVWY")

print(f"Parsing {raw_path}...")

total = 0
retained = 0
ec_count = 0

with gzip.open(raw_path, "rt", encoding="utf-8", errors="ignore") as f_in, \
     open(out_tsv, "w", newline="", encoding="utf-8") as f_tsv, \
     open(out_fasta, "w", encoding="utf-8") as f_fa:

    writer = csv.writer(f_tsv, delimiter="\t")
    writer.writerow(["id", "name", "ec_number", "length", "sequence"])

    cur_header = ""
    cur_seq = []

    def process_record(header, seq_list):
        global retained, ec_count
        seq = "".join(seq_list).upper()
        if not seq:
            return

        if 30 <= len(seq) <= 1024 and set(seq).issubset(valid_aas):
            header_clean = header.lstrip(">").strip()
            parts = header_clean.split(" ", 1)
            id_block = parts[0]
            desc_block = parts[1] if len(parts) > 1 else ""

            id_parts = id_block.split("|")
            acc = id_parts[1] if len(id_parts) > 1 else id_block
            name = id_parts[2] if len(id_parts) > 2 else id_block

            # Search full header for EC pattern
            ec_match = re.search(r"EC=([\d\.\-]+)", header_clean)
            if ec_match:
                ec_number = ec_match.group(1).rstrip(";")
                ec_count += 1
            else:
                ec_number = "None"

            writer.writerow([acc, name, ec_number, len(seq), seq])
            f_fa.write(f">{acc}|{name}|EC={ec_number}\n{seq}\n")
            retained += 1

    for line in f_in:
        line = line.strip()
        if line.startswith(">"):
            if cur_header:
                process_record(cur_header, cur_seq)
            total += 1
            cur_header = line
            cur_seq = []
            if total % 100000 == 0:
                print(f"Parsed {total} records...")
        else:
            cur_seq.append(line)

    if cur_header:
        process_record(cur_header, cur_seq)

print(f"\nDone! Total parsed: {total}")
print(f"Retained sequences: {retained}")
print(f"Sequences with verified EC numbers: {ec_count}")
