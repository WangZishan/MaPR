"""
Utility functions for the MaPR package.
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def matrix_true_positions(mat, method="all"):
    """
    Return a DataFrame of row/column names corresponding to True values in a boolean matrix.

    Equivalent to the R helper ``Matrix_True_RowColNames``.

    Parameters
    ----------
    mat : pd.DataFrame
        A boolean (or 0/1) square DataFrame with identical row and column names.
    method : str
        'all'       – consider all True values (default).
        'lowertri'  – consider only the lower triangle.
        'uppertri'  – consider only the upper triangle.

    Returns
    -------
    pd.DataFrame
        Two-column DataFrame with columns 'Rownames' and 'Colnames'.
    """
    m = mat.copy().astype(bool)

    if method == "lowertri":
        upper = np.triu(np.ones(m.shape, dtype=bool), k=1)
        m.values[upper] = False
    elif method == "uppertri":
        lower = np.tril(np.ones(m.shape, dtype=bool), k=-1)
        m.values[lower] = False

    rows, cols = np.where(m.values)
    return pd.DataFrame(
        {"Rownames": m.index[rows], "Colnames": m.columns[cols]}
    )


# ---------------------------------------------------------------------------
# Multiple-testing adjustment method name mapping (R → statsmodels)
# ---------------------------------------------------------------------------
_ADJUST_MAP = {
    "BH": "fdr_bh",
    "fdr_bh": "fdr_bh",
    "BY": "fdr_by",
    "fdr_by": "fdr_by",
    "bonferroni": "bonferroni",
    "holm": "holm",
    "hochberg": "fdr_bh",   # approximate
    "hommel": "fdr_bh",     # approximate
    "none": None,
}


def _sm_method(adjust):
    """Return the statsmodels method string for an R-style adjust argument."""
    return _ADJUST_MAP.get(adjust, "fdr_bh")


# ---------------------------------------------------------------------------
# Pairwise correlation with multiple-testing correction
# ---------------------------------------------------------------------------

def pairwise_corr(data, method="spearman", adjust="BH"):
    """
    Compute a pairwise correlation matrix and a matrix of adjusted p-values
    for a (samples × genes) DataFrame, using pairwise-complete observations.

    Parameters
    ----------
    data : pd.DataFrame
        Rows = samples, columns = genes/proteins.
    method : str
        'spearman' (default) or 'pearson'.
    adjust : str
        Multiple-testing correction method (default 'BH').

    Returns
    -------
    corr_df : pd.DataFrame
        Symmetric correlation matrix indexed/named by gene names.
    pval_df : pd.DataFrame
        Symmetric adjusted-p-value matrix indexed/named by gene names.
    """
    genes = list(data.columns)
    n = len(genes)
    X = data.values.astype(float)

    corr_mat = np.full((n, n), np.nan)
    np.fill_diagonal(corr_mat, 1.0)

    raw_pvals = []
    upper_idx = []

    for i in range(n):
        for j in range(i + 1, n):
            xi, xj = X[:, i], X[:, j]
            mask = ~(np.isnan(xi) | np.isnan(xj))
            if mask.sum() >= 3:
                xi_c, xj_c = xi[mask], xj[mask]
                if method == "spearman":
                    r, p = stats.spearmanr(xi_c, xj_c)
                else:
                    r, p = stats.pearsonr(xi_c, xj_c)
                corr_mat[i, j] = r
                corr_mat[j, i] = r
            else:
                p = np.nan
            raw_pvals.append(p)
            upper_idx.append((i, j))

    raw_arr = np.array(raw_pvals, dtype=float)
    pval_mat = np.full((n, n), np.nan)
    np.fill_diagonal(pval_mat, 0.0)

    valid = ~np.isnan(raw_arr)
    adj_pvals = np.full(len(raw_arr), np.nan)

    sm = _sm_method(adjust)
    if sm is not None and valid.sum() > 0:
        _, adj_p, _, _ = multipletests(raw_arr[valid], method=sm)
        adj_pvals[valid] = adj_p
    else:
        adj_pvals = raw_arr  # no correction

    for k, (i, j) in enumerate(upper_idx):
        pval_mat[i, j] = adj_pvals[k]
        pval_mat[j, i] = adj_pvals[k]

    corr_df = pd.DataFrame(corr_mat, index=genes, columns=genes)
    pval_df = pd.DataFrame(pval_mat, index=genes, columns=genes)
    return corr_df, pval_df


# ---------------------------------------------------------------------------
# Partial Spearman correlation test
# ---------------------------------------------------------------------------

def partial_spearman_test(x, y, z):
    """
    Compute the Spearman partial correlation between *x* and *y*,
    controlling for *z*.  Equivalent to ``ppcor::spcor.test`` in R.

    Parameters
    ----------
    x, y, z : array-like
        Numeric vectors of equal length (no NaNs expected).

    Returns
    -------
    estimate : float
        Partial Spearman correlation coefficient.
    p_value : float
        Two-sided p-value.
    """
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)

    # Rank-transform
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rz = stats.rankdata(z)

    # Pairwise Pearson correlations on ranks
    rxy = np.corrcoef(rx, ry)[0, 1]
    rxz = np.corrcoef(rx, rz)[0, 1]
    ryz = np.corrcoef(ry, rz)[0, 1]

    denom = np.sqrt((1.0 - rxz ** 2) * (1.0 - ryz ** 2))
    if denom == 0:
        return np.nan, np.nan

    r_partial = (rxy - rxz * ryz) / denom
    r_partial = np.clip(r_partial, -1.0, 1.0)

    n = len(x)
    df = n - 3  # 1 control variable
    if df <= 0:
        return r_partial, np.nan

    t_stat = r_partial * np.sqrt(df) / np.sqrt(max(1.0 - r_partial ** 2, 1e-15))
    p_value = 2.0 * stats.t.sf(abs(t_stat), df=df)

    return float(r_partial), float(p_value)


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------

def write_table(df, path, **kwargs):
    """Write a DataFrame to a tab-separated file (optionally gzipped)."""
    kw = dict(sep="\t", index=True, quoting=3)  # quoting=3 → QUOTE_NONE
    kw.update(kwargs)
    df.to_csv(path, **kw)
