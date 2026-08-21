import csv

splits = ['train', 'val', 'test']

for s in splits:
    in_file = f"data/splits/{s}.tsv"
    out_fasta = f"data/splits/{s}.fasta"
    print(f"Exporting {in_file} -> {out_fasta}...")
    
    count = 0
    with open(in_file, 'r', encoding='utf-8') as f_in, open(out_fasta, 'w', encoding='utf-8') as f_out:
        reader = csv.DictReader(f_in, delimiter='\t')
        for row in reader:
            f_out.write(f">{row['id']}|EC={row['ec_number']}\n{row['sequence']}\n")
            count += 1
    print(f"  Wrote {count} sequences.")
