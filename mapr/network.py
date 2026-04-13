"""
Network — construct a post-transcriptional regulatory network.

Translates the R ``Network`` function from the original MaPR package.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import (
    matrix_true_positions,
    pairwise_corr,
    partial_spearman_test,
    write_table,
)


def network(
    mrna_profile: pd.DataFrame,
    protein_profile: pd.DataFrame,
    network_type: str = "ProteinSpecific",
    output_file_name: str = "Network.txt",
    method: str = "spearman",
    adjust: str = "BH",
    adjust_cutoff: float = 0.01,
    mrna_profile_na_ratio: float | None = None,
    protein_profile_na_ratio: float | None = None,
    mrna_profile_zero_ratio: float | None = None,
    protein_profile_zero_ratio: float | None = None,
    profile_na_ratio: float = 0.3,
) -> pd.DataFrame | None:
    """
    Construct a post-transcriptional regulatory network from paired transcriptomic
    and proteomic data.

    Equivalent to the R ``Network`` function in MaPR.

    Parameters
    ----------
    mrna_profile : pd.DataFrame
        mRNA expression matrix with **genes as rows** and **samples as columns**.
    protein_profile : pd.DataFrame
        Protein abundance matrix with **genes as rows** and **samples as columns**.
    network_type : str
        One of:

        - ``'ProteinSpecific'`` (default) — edges significant in the protein
          co-expression network but *not* in the mRNA co-expression network.
        - ``'mRNASpecific'`` — significant in mRNA but not protein co-expression.
        - ``'BothSig'`` — significant in both networks.

    output_file_name : str
        Path / filename for the network edge table.  Intermediary correlation and
        FDR matrices are written to the same directory with prefixes
        ``mRNACoexpCor``, ``mRNACoexpPvalFDR``, ``ProteinCoexpCor``,
        ``ProteinCoexpPvalFDR``.  Use a ``.gz`` suffix for gzip-compressed output.
    method : str
        Correlation method, ``'spearman'`` (default) or ``'pearson'``.
    adjust : str
        Multiple-testing correction method passed to
        ``statsmodels.stats.multitest.multipletests``.  Accepts R-style names
        (``'BH'``, ``'BY'``, ``'bonferroni'``, ``'holm'``).
    adjust_cutoff : float
        Adjusted p-value threshold for declaring a co-expression edge significant
        (default 0.01).
    mrna_profile_na_ratio : float or None
        If not None, filter out mRNA rows where the fraction of NaN values exceeds
        this threshold.
    protein_profile_na_ratio : float or None
        Same as above for the protein profile.
    mrna_profile_zero_ratio : float or None
        If not None, filter out mRNA rows where the fraction of zero values exceeds
        this threshold.
    protein_profile_zero_ratio : float or None
        Same as above for the protein profile.
    profile_na_ratio : float
        For each candidate edge, skip the partial-correlation test when the fraction
        of samples with a missing value (across protein_i, protein_j, or mRNA_j)
        exceeds this threshold (default 0.3).

    Returns
    -------
    pd.DataFrame or None
        Edge table with columns ``['Regulator', 'Target', 'estimate', 'p.value']``,
        or ``None`` when no significant edges are found.  The table is also written
        to *output_file_name*.
    """
    # ------------------------------------------------------------------ #
    # 1. Report input dimensions                                           #
    # ------------------------------------------------------------------ #
    print(
        f"The input mrna_profile consists of {mrna_profile.shape[0]} mRNAs "
        f"and {mrna_profile.shape[1]} samples"
    )
    print(
        f"The input protein_profile consists of {protein_profile.shape[0]} proteins "
        f"and {protein_profile.shape[1]} samples"
    )

    # ------------------------------------------------------------------ #
    # 2. Optional filtering                                                #
    # ------------------------------------------------------------------ #
    def _na_frac(df):
        return df.isna().sum(axis=1) / df.shape[1]

    def _zero_frac(df):
        return (df == 0).sum(axis=1) / df.shape[1]

    if mrna_profile_na_ratio is not None:
        mrna_profile = mrna_profile[_na_frac(mrna_profile) < mrna_profile_na_ratio]
    if protein_profile_na_ratio is not None:
        protein_profile = protein_profile[
            _na_frac(protein_profile) < protein_profile_na_ratio
        ]
    if mrna_profile_zero_ratio is not None:
        mrna_profile = mrna_profile[_zero_frac(mrna_profile) < mrna_profile_zero_ratio]
    if protein_profile_zero_ratio is not None:
        protein_profile = protein_profile[
            _zero_frac(protein_profile) < protein_profile_zero_ratio
        ]

    print(
        f"There are {mrna_profile.shape[0]} mRNAs with enough mRNA expression values"
    )
    print(
        f"There are {protein_profile.shape[0]} proteins with enough protein expression values"
    )

    # ------------------------------------------------------------------ #
    # 3. Overlapping genes                                                 #
    # ------------------------------------------------------------------ #
    overlap_genes = mrna_profile.index.intersection(protein_profile.index)
    print(
        f"There are {len(overlap_genes)} overlapped genes for mRNA/protein profile "
        f"with enough expression values"
    )

    if len(overlap_genes) == 0:
        print("No overlapping genes found. Exiting.")
        return None

    # Subset to overlapping genes; transpose to (samples × genes)
    mrna_sub = mrna_profile.loc[overlap_genes].T       # shape: samples × genes
    protein_sub = protein_profile.loc[overlap_genes].T  # shape: samples × genes

    # ------------------------------------------------------------------ #
    # 4. Pairwise co-expression networks                                   #
    # ------------------------------------------------------------------ #
    print("Computing mRNA co-expression network …")
    mrna_corr, mrna_fdr = pairwise_corr(mrna_sub, method=method, adjust=adjust)

    print("Computing protein co-expression network …")
    protein_corr, protein_fdr = pairwise_corr(protein_sub, method=method, adjust=adjust)

    # ------------------------------------------------------------------ #
    # 5. Write intermediate matrices                                        #
    # ------------------------------------------------------------------ #
    import os as _os

    _dir  = _os.path.dirname(output_file_name) or "."
    _base = _os.path.basename(output_file_name)

    def _out(prefix):
        return _os.path.join(_dir, f"{prefix}{_base}")

    write_table(mrna_corr,    _out("mRNACoexpCor"),       index=True)
    write_table(mrna_fdr,     _out("mRNACoexpPvalFDR"),   index=True)
    write_table(protein_corr, _out("ProteinCoexpCor"),    index=True)
    write_table(protein_fdr,  _out("ProteinCoexpPvalFDR"), index=True)

    # ------------------------------------------------------------------ #
    # 6. Determine significant edges per network type                      #
    # ------------------------------------------------------------------ #
    valid_types = {"mRNASpecific", "ProteinSpecific", "BothSig"}
    if network_type not in valid_types:
        print("There is no this network type")
        return None

    mrna_sig   = mrna_fdr < adjust_cutoff
    protein_sig = protein_fdr < adjust_cutoff

    if network_type == "mRNASpecific":
        sig_mask = mrna_sig & ~protein_sig
    elif network_type == "ProteinSpecific":
        sig_mask = ~mrna_sig & protein_sig
    else:  # BothSig
        sig_mask = mrna_sig & protein_sig

    # Remove self-edges
    np.fill_diagonal(sig_mask.values, False)

    if sig_mask.values.sum() == 0:
        print("There is no significant translation regulation")
        return None

    # ------------------------------------------------------------------ #
    # 7. Build edge table & compute partial correlations                   #
    # ------------------------------------------------------------------ #
    edges = matrix_true_positions(sig_mask)
    edges.columns = ["Regulator", "Target"]
    edges["estimate"] = np.nan
    edges["p.value"]  = np.nan

    protein_arr = protein_sub.values  # samples × genes
    mrna_arr    = mrna_sub.values     # samples × genes
    gene_list   = list(protein_sub.columns)
    gene_idx    = {g: i for i, g in enumerate(gene_list)}

    for row_i, row in edges.iterrows():
        reg, tgt = row["Regulator"], row["Target"]
        p1 = protein_arr[:, gene_idx[reg]]   # protein level of regulator
        p2 = protein_arr[:, gene_idx[tgt]]   # protein level of target
        m2 = mrna_arr[:, gene_idx[tgt]]      # mRNA level of target

        na_mask = np.isnan(p1) | np.isnan(p2) | np.isnan(m2)
        na_frac = na_mask.sum() / len(p1)

        if na_frac < profile_na_ratio:
            ok = ~na_mask
            est, pval = partial_spearman_test(p1[ok], p2[ok], m2[ok])
            edges.at[row_i, "estimate"] = est
            edges.at[row_i, "p.value"]  = pval

    # ------------------------------------------------------------------ #
    # 8. Write network output                                              #
    # ------------------------------------------------------------------ #
    write_table(edges, output_file_name, index=False)

    return edges
