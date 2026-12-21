"""Read simulation that RETAINS genomic coordinates, for the gene axis.

`simulate_reads` in reads.py keeps only the true taxid, which is all the taxon
axis needs. The gene axis needs to know which CDS a read overlaps, so it needs
`(contig, start, end, strand)` as well.

THE CONSTRAINT THAT SHAPES THIS FILE. E19C joins the two coordinates on read id.
If the taxon axis shifted even slightly -- different reads, different errors --
then theta_c = 122.4 degrees and every other E14 number would stop applying to
these reads. So this function reproduces `simulate_reads` EXACTLY: same
parameters, same RNG call sequence, same order. Given the same seed and the same
genomes it emits byte-identical sequences; it only records more about them.

`assert_identical_to_baseline` below checks that claim rather than trusting it.
"""
from __future__ import annotations
import numpy as np

from .reads import revcomp


def simulate_reads_coord(genomes, abundances, n_reads, rng, read_len=150,
                         err_rate=0.005):
    """Same reads as reads.simulate_reads, plus coordinates.

    Returns list of dicts:
        read_id, seq, taxid, name, contig, start, end, strand

    start/end are 0-based half-open coordinates ON THE FORWARD STRAND of the
    contig, regardless of which strand the read was emitted from. That is what
    the CDS interval index is keyed on, so overlap is a plain interval test.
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
        L = np.array([len(s) for _, s in contigs], float)
        w = L / L.sum()
        pick = rng.choice(len(contigs), size=k, p=w)
        for ci in pick:
            hdr, seq = contigs[ci]
            if len(seq) <= read_len:
                continue
            st = int(rng.integers(0, len(seq) - read_len))
            r = seq[st:st + read_len].upper()
            strand = 1
            if rng.random() < 0.5:
                r = revcomp(r)
                strand = -1
            if err_rate > 0:
                a = np.frombuffer(r.encode(), dtype="S1").astype("U1").copy()
                hit = rng.random(len(a)) < err_rate
                if hit.any():
                    a[hit] = bases[rng.integers(0, 4, hit.sum())]
                r = "".join(a)
            rid += 1
            out.append(dict(read_id=f"r{rid}_taxid_{taxid}", seq=r,
                            taxid=int(taxid), name=name,
                            contig=hdr.split()[0], start=st, end=st + read_len,
                            strand=strand))
    return out


def assert_identical_to_baseline(genomes, abundances, n_reads, seed,
                                 read_len=150, err_rate=0.005):
    """Prove the coordinate version emits the same reads as the baseline.

    Not a formality: if this ever fails, the read-id join in E19C is comparing
    two different read sets and every joint-frame number is meaningless.
    """
    from .reads import simulate_reads
    a = simulate_reads(genomes, abundances, n_reads,
                       np.random.default_rng(seed), read_len, err_rate)
    b = simulate_reads_coord(genomes, abundances, n_reads,
                             np.random.default_rng(seed), read_len, err_rate)
    if len(a) != len(b):
        return False, f"length differs: {len(a)} vs {len(b)}"
    for (rid, seq, tid, nm), d in zip(a, b):
        if rid != d["read_id"] or seq != d["seq"] or tid != d["taxid"]:
            return False, f"mismatch at {rid}: {seq[:20]} vs {d['seq'][:20]}"
    return True, f"{len(a)} reads identical"


def assign_gene_truth(read, cds_index, boundary="max_overlap"):
    """True gene family of a read, from the CDS intervals it overlaps.

    cds_index[species][contig] = sorted [[start, end, strand, cds_id, prot, uni]]

    Convention, stated in advance (E19B design section 3.4):
      - overlaps exactly one CDS   -> that CDS
      - overlaps two or more       -> the one covering MORE nucleotides;
                                      ties broken by lower start coordinate
      - overlaps none              -> the mandatory `intergenic` leaf

    Returns (cds_id or "intergenic", overlap_bp, n_overlapping).

    NOTE ON EARLY EXIT. Bacterial CDS genuinely overlap: measured over the 11
    genomes there are 5,535 overlapping interval pairs, 30 of them fully nested,
    with a maximum overlap span of 2,673 bp. Stopping the scan at the first
    interval starting past the read would therefore miss real CDS, so the scan
    runs over every interval that can possibly reach the read and exits only on
    `a >= e` AFTER the sorted list is exhausted of candidates. `ivs` is sorted by
    start, so `bisect` gives the first index whose start is past the read; every
    earlier interval is tested because a long CDS starting far to the left can
    still cover it.
    """
    by_contig = cds_index.get(read["name"], {})
    ivs = by_contig.get(read["contig"], [])
    s, e = read["start"], read["end"]
    best, best_ov, n_hit = None, 0, 0
    for iv in ivs:
        a, b = iv[0], iv[1]
        if a >= e:
            break                      # sorted by start: no later one can reach
        if b <= s:
            continue                   # ends before the read; keep scanning
        ov = min(e, b) - max(s, a)
        if ov <= 0:
            continue
        n_hit += 1
        if ov > best_ov or (ov == best_ov and best is not None and a < best[0]):
            best, best_ov = iv, ov
    if best is None:
        return "intergenic", 0, 0
    return best[3], best_ov, n_hit
