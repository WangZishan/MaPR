# MaPR — Master regulators of Protein abundance

Python implementation of the **MaPR** package, originally written in R by
Zishan Wang and Kuan-lin Huang (Icahn School of Medicine at Mount Sinai).

The original R package is available at
[Huang-lab/MaPR](https://github.com/Huang-lab/MaPR).

---

## Introduction

MaPR exposes two main functions: **`network`** and **`mapr`**.

The **`network`** function (with `network_type="ProteinSpecific"`) constructs a
post-transcriptional regulatory network by simultaneously analysing transcriptomic
and proteomic data from the same cohort.  It identifies gene pairs whose
co-expression is significant at the protein level but not at the mRNA level,
then uses partial Spearman correlation to quantify the strength of each putative
regulatory relationship while controlling for mRNA co-variation.

The **`mapr`** function predicts master protein abundance regulators based on a
permutation test applied to the regulatory network produced by `network`.

---

## Installation

```bash
pip install git+https://github.com/WangZishan/MaPR.git
```

Or clone and install in editable mode:

```bash
git clone https://github.com/WangZishan/MaPR.git
cd MaPR
pip install -e .
```

### Dependencies

| Package | Version |
|---------|---------|
| numpy | ≥ 1.21 |
| pandas | ≥ 1.3 |
| scipy | ≥ 1.7 |
| statsmodels | ≥ 0.13 |

---

## Quick start

```python
import pandas as pd
from mapr import network, mapr

# ── Load data ──────────────────────────────────────────────────────────────
# Both DataFrames must have genes as rows and samples as columns.
mrna    = pd.read_csv("mrna_profile.tsv",    sep="\t", index_col=0)
protein = pd.read_csv("protein_profile.tsv", sep="\t", index_col=0)

# ── Step 1: Build post-transcriptional regulatory network ──────────────────
net = network(
    mrna_profile    = mrna,
    protein_profile = protein,
    network_type    = "ProteinSpecific",   # edges significant in protein but not mRNA
    output_file_name= "Network.txt",
    method          = "spearman",
    adjust          = "BH",
    adjust_cutoff   = 0.01,
    mrna_profile_na_ratio    = 0.3,        # drop mRNAs with >30 % missing
    protein_profile_na_ratio = 0.3,
)

# ── Step 2: Identify master regulators ────────────────────────────────────
regulators = mapr(
    network  = net,
    adjust   = "BH",
    adjust_cutoff = 0.01,
    rand     = 1000,
    random_state  = 42,   # for reproducibility
)

print(regulators.head())
```

---

## Function reference

### `network`

```
network(
    mrna_profile,
    protein_profile,
    network_type             = "ProteinSpecific",
    output_file_name         = "Network.txt",
    method                   = "spearman",
    adjust                   = "BH",
    adjust_cutoff            = 0.01,
    mrna_profile_na_ratio    = None,
    protein_profile_na_ratio = None,
    mrna_profile_zero_ratio  = None,
    protein_profile_zero_ratio = None,
    profile_na_ratio         = 0.3,
) -> pd.DataFrame | None
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mrna_profile` | `pd.DataFrame` | — | mRNA matrix (genes × samples) |
| `protein_profile` | `pd.DataFrame` | — | Protein matrix (genes × samples) |
| `network_type` | `str` | `"ProteinSpecific"` | `"ProteinSpecific"`, `"mRNASpecific"`, or `"BothSig"` |
| `output_file_name` | `str` | `"Network.txt"` | Output file path (`.gz` suffix for gzip) |
| `method` | `str` | `"spearman"` | Correlation method |
| `adjust` | `str` | `"BH"` | Multiple-testing correction |
| `adjust_cutoff` | `float` | `0.01` | FDR threshold |
| `mrna_profile_na_ratio` | `float \| None` | `None` | Filter mRNA rows by max NA fraction |
| `protein_profile_na_ratio` | `float \| None` | `None` | Filter protein rows by max NA fraction |
| `mrna_profile_zero_ratio` | `float \| None` | `None` | Filter mRNA rows by max zero fraction |
| `protein_profile_zero_ratio` | `float \| None` | `None` | Filter protein rows by max zero fraction |
| `profile_na_ratio` | `float` | `0.3` | Skip partial-corr test when sample NA > this |

**Returns** a `pd.DataFrame` with columns `Regulator`, `Target`, `estimate`,
`p.value`, or `None` if no significant edges are found.  Intermediate
co-expression matrices are also written to disk.

---

### `mapr`

```
mapr(
    network,
    adjust          = "BH",
    adjust_cutoff   = 0.01,
    rand            = 1000,
    output_file_name= "NetworkRegulatorDegreeSignificance.txt",
    random_state    = None,
) -> pd.DataFrame
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `network` | `pd.DataFrame` | — | Edge table from `network()` |
| `adjust` | `str` | `"BH"` | FDR method for network p-values |
| `adjust_cutoff` | `float` | `0.01` | FDR threshold |
| `rand` | `int` | `1000` | Number of permutations |
| `output_file_name` | `str` | `"NetworkRegulatorDegreeSignificance.txt"` | Output file path |
| `random_state` | `int \| None` | `None` | RNG seed for reproducibility |

**Returns** a `pd.DataFrame` with columns `Regulator`, `Freq`, `Significance`
(empirical p-value).

---

## Differences from the R version

| Aspect | R | Python |
|--------|---|--------|
| Partial correlation | `ppcor::spcor.test` | Custom implementation (identical formula) |
| Pairwise correlation + FDR | `psych::corr.test` | `scipy.stats` + `statsmodels.multipletests` |
| p-value adjustment | `p.adjust` | `statsmodels.stats.multitest.multipletests` |
| Random sampling | `base::sample` (without replacement) | `numpy.random.Generator.choice` (without replacement) |
| Reproducibility | `set.seed()` | `random_state` parameter in `mapr()` |

---

## Citation

If you use MaPR in your work, please cite:

> Wang Z, Huang KL. *MaPR: Master regulators of Protein abundance.* [Under submission]

---

## Contact

- Zishan Wang — zishan.wang@mssm.edu  
- Kuan-lin Huang — kuan-lin.huang@mssm.edu
