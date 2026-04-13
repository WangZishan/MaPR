"""
MaPR — identify master protein abundance regulators.

Translates the R ``MaPR`` function from the original MaPR package.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .utils import _sm_method, write_table


def mapr(
    network: pd.DataFrame,
    adjust: str = "BH",
    adjust_cutoff: float = 0.01,
    rand: int = 1000,
    output_file_name: str = "NetworkRegulatorDegreeSignificance.txt",
    random_state: int | None = None,
) -> pd.DataFrame:
    """
    Identify master protein abundance regulators using permutation testing.

    Equivalent to the R ``MaPR`` function in the original package.

    Parameters
    ----------
    network : pd.DataFrame
        Edge table produced by :func:`mapr.network.network`.  Must contain
        columns ``'Regulator'`` and ``'p.value'``.
    adjust : str
        Multiple-testing correction method for the network p-values (default ``'BH'``).
    adjust_cutoff : float
        FDR threshold to select significant edges (default 0.01).
    rand : int
        Number of permutations for the significance test (default 1000).
    output_file_name : str
        Path / filename for the regulator degree significance table.
    random_state : int or None
        Seed for the random number generator to ensure reproducibility.
        Pass ``None`` (default) for non-deterministic results.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:

        - ``'Regulator'`` — gene / protein name.
        - ``'Freq'``      — number of significant targets in the real network.
        - ``'Significance'`` — empirical p-value from permutation test (fraction of
          random samples where the sampled count ≥ real count).

        The table is also written to *output_file_name*.
    """
    rng = np.random.default_rng(random_state)

    # ------------------------------------------------------------------ #
    # 1. FDR-correct the partial-correlation p-values in the network       #
    # ------------------------------------------------------------------ #
    net = network.copy()
    valid_mask = net["p.value"].notna()
    adj_pvals = np.full(len(net), np.nan)

    sm = _sm_method(adjust)
    if sm is not None and valid_mask.sum() > 0:
        _, adj_p, _, _ = multipletests(
            net.loc[valid_mask, "p.value"].values, method=sm
        )
        adj_pvals[valid_mask.values] = adj_p
    else:
        adj_pvals[valid_mask.values] = net.loc[valid_mask, "p.value"].values

    net["FDR"] = adj_pvals

    # ------------------------------------------------------------------ #
    # 2. Significant sub-network                                           #
    # ------------------------------------------------------------------ #
    net_sig = net[net["FDR"].notna() & (net["FDR"] < adjust_cutoff)].copy()
    n_sig = len(net_sig)

    if n_sig == 0:
        print("No significant edges found in the network after FDR correction.")
        return pd.DataFrame(columns=["Regulator", "Freq", "Significance"])

    # ------------------------------------------------------------------ #
    # 3. Real regulator degrees                                            #
    # ------------------------------------------------------------------ #
    reg_counts = (
        net_sig["Regulator"]
        .value_counts()
        .reset_index()
    )
    reg_counts.columns = ["Regulator", "Freq"]
    reg_counts = reg_counts.reset_index(drop=True)
    reg_counts["Significance"] = 0

    regulators = reg_counts["Regulator"].values
    real_freq  = reg_counts["Freq"].values

    # ------------------------------------------------------------------ #
    # 4. Permutation test                                                  #
    # ------------------------------------------------------------------ #
    all_regulators = net["Regulator"].values  # pool to sample from

    for _ in range(rand):
        # Sample n_sig rows (with replacement matching R's sample())
        sampled = net.iloc[rng.choice(len(net), size=n_sig, replace=False)]
        counts = sampled["Regulator"].value_counts()
        for k, reg in enumerate(regulators):
            sampled_count = counts.get(reg, 0)
            if sampled_count >= real_freq[k]:
                reg_counts.at[k, "Significance"] += 1

    reg_counts["Significance"] = reg_counts["Significance"] / rand

    # ------------------------------------------------------------------ #
    # 5. Write output                                                      #
    # ------------------------------------------------------------------ #
    write_table(reg_counts, output_file_name, index=False)

    return reg_counts
