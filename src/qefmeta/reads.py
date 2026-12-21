"""Read simulation from real genomes, with ground truth retained.

This is the piece that makes G3 possible.  Proposition 1 is a statement about
tau -- the true source taxon of every read -- which no real cohort provides.
By sampling reads directly from known reference genomes we know tau exactly,
and can then send those reads through REAL Kraken 2 and check containment
against ground truth.

The read id carries the true taxid, so the classifier's output can be joined
back to truth without trusting anything the classifier says.
"""
from __future__ import annotations
import gzip
import numpy as np

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def read_fasta(path):
    """Return list of (header, sequence). Handles .gz."""
    op = gzip.open if str(path).endswith(".gz") else open
    seqs, name, buf = [], None, []
    with op(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    seqs.append((name, "".join(buf)))
                name, buf = line[1:], []
            else:
                buf.append(line)
    if name is not None:
        seqs.append((name, "".join(buf)))
    return seqs


def revcomp(s):
    return s.translate(COMP)[::-1]


def simulate_reads(genomes, abundances, n_reads, rng, read_len=150,
                   err_rate=0.005):
    """Sample reads from real genome sequences.

    genomes    : dict name -> (taxid, [(hdr, seq), ...])
    abundances : dict name -> relative abundance (sums to 1)
    Returns list of (read_id, sequence, true_taxid, true_name).

    Errors are iid substitutions at err_rate, which is the dominant error mode
    for Illumina and is what perturbs k-mer matching in Kraken 2.
    """
    names = list(genomes)
    p = np.array([abundances.get(n, 0.0) for n in names], float)
    p = p / p.sum()
    counts = rng.multinomial(n_reads, p)
    bases = np.array(list("ACGT"))
    out = []
    rid = 0
    for name, k in zip(names, counts):
        if k == 0:
            continue
        taxid, contigs = genomes[name]
        # weight contigs by length so sampling is uniform over the genome
        L = np.array([len(s) for _, s in contigs], float)
        w = L / L.sum()
        pick = rng.choice(len(contigs), size=k, p=w)
        for ci in pick:
            seq = contigs[ci][1]
            if len(seq) <= read_len:
                continue
            st = int(rng.integers(0, len(seq) - read_len))
            r = seq[st:st + read_len].upper()
            if rng.random() < 0.5:
                r = revcomp(r)
            if err_rate > 0:
                a = np.frombuffer(r.encode(), dtype="S1").astype("U1").copy()
                hit = rng.random(len(a)) < err_rate
                if hit.any():
                    a[hit] = bases[rng.integers(0, 4, hit.sum())]
                r = "".join(a)
            rid += 1
            out.append((f"r{rid}_taxid_{taxid}", r, taxid, name))
    return out


def write_fasta(reads, path):
    with open(path, "w") as fh:
        for rid, seq, _, _ in reads:
            fh.write(f">{rid}\n{seq}\n")
    return path
