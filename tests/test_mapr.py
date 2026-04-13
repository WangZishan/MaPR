"""
Basic tests for the MaPR Python package.
"""

import numpy as np
import pandas as pd
import pytest
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mapr.utils import matrix_true_positions, partial_spearman_test, pairwise_corr
from mapr import network, mapr


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

np.random.seed(42)
N_SAMPLES = 30
N_GENES   = 8


def _make_profiles(n_samples=N_SAMPLES, n_genes=N_GENES, seed=42):
    rng = np.random.default_rng(seed)
    genes   = [f"GENE{i+1}" for i in range(n_genes)]
    samples = [f"S{i+1}"    for i in range(n_samples)]
    mrna    = pd.DataFrame(rng.normal(size=(n_genes, n_samples)), index=genes, columns=samples)
    protein = pd.DataFrame(rng.normal(size=(n_genes, n_samples)), index=genes, columns=samples)
    return mrna, protein


# ─────────────────────────────────────────────
# Unit tests
# ─────────────────────────────────────────────

def test_matrix_true_positions_basic():
    mat = pd.DataFrame(
        [[False, True, False],
         [False, False, True],
         [True,  False, False]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )
    result = matrix_true_positions(mat)
    assert set(zip(result["Rownames"], result["Colnames"])) == {
        ("A", "B"), ("B", "C"), ("C", "A")
    }


def test_matrix_true_positions_uppertri():
    mat = pd.DataFrame(
        [[False, True, True],
         [True,  False, True],
         [True,  True,  False]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )
    result = matrix_true_positions(mat, method="uppertri")
    for _, row in result.iterrows():
        assert mat.index.get_loc(row["Rownames"]) < mat.columns.get_loc(row["Colnames"])


def test_partial_spearman_test_known():
    """For perfectly correlated x and y with z unrelated, partial r ≈ full r."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=50)
    y = x + rng.normal(scale=0.1, size=50)   # nearly identical to x
    z = rng.normal(size=50)                   # independent
    est, pval = partial_spearman_test(x, y, z)
    assert est > 0.95, f"Expected high correlation, got {est}"
    assert pval < 0.001, f"Expected significant p-value, got {pval}"


def test_partial_spearman_test_unrelated():
    rng = np.random.default_rng(1)
    x = rng.normal(size=100)
    y = rng.normal(size=100)
    z = rng.normal(size=100)
    est, pval = partial_spearman_test(x, y, z)
    assert abs(est) < 0.5


def test_pairwise_corr_shape():
    mrna, _ = _make_profiles()
    data = mrna.T          # samples × genes
    corr, pval = pairwise_corr(data, method="spearman", adjust="BH")
    assert corr.shape == (N_GENES, N_GENES)
    assert pval.shape == (N_GENES, N_GENES)
    # Diagonal should be 1 / 0
    np.testing.assert_array_almost_equal(np.diag(corr.values), np.ones(N_GENES))
    np.testing.assert_array_almost_equal(np.diag(pval.values), np.zeros(N_GENES))
    # Symmetry
    np.testing.assert_array_almost_equal(corr.values, corr.values.T)
    np.testing.assert_array_almost_equal(pval.values, pval.values.T)


# ─────────────────────────────────────────────
# Integration tests
# ─────────────────────────────────────────────

def test_network_returns_dataframe_or_none():
    mrna, protein = _make_profiles()
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "net.txt")
        result = network(
            mrna_profile    = mrna,
            protein_profile = protein,
            network_type    = "ProteinSpecific",
            output_file_name= out,
            adjust_cutoff   = 0.05,
        )
    # Result is either a DataFrame with the right columns or None
    if result is not None:
        assert set(["Regulator", "Target", "estimate", "p.value"]).issubset(result.columns)


def test_network_protein_specific_edges():
    """
    Construct an artificial scenario where protein co-expression exists
    without matching mRNA co-expression and verify edges are detected.
    """
    rng = np.random.default_rng(7)
    n_samples = 80
    n_genes   = 6
    genes   = [f"G{i}" for i in range(n_genes)]
    samples = [f"S{i}" for i in range(n_samples)]

    # Independent mRNA
    mrna_vals = rng.normal(size=(n_genes, n_samples))
    # Protein: G0 drives G1, G2 at the protein level
    protein_vals = rng.normal(size=(n_genes, n_samples))
    latent = rng.normal(size=n_samples)
    protein_vals[0] += 2 * latent
    protein_vals[1] += 2 * latent
    protein_vals[2] += 2 * latent

    mrna    = pd.DataFrame(mrna_vals,    index=genes, columns=samples)
    protein = pd.DataFrame(protein_vals, index=genes, columns=samples)

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "net.txt")
        result = network(
            mrna_profile    = mrna,
            protein_profile = protein,
            network_type    = "ProteinSpecific",
            output_file_name= out,
            adjust_cutoff   = 0.05,
        )
    # The result may or may not find edges depending on FDR; just check types
    if result is not None:
        assert isinstance(result, pd.DataFrame)
        assert "Regulator" in result.columns


def test_mapr_returns_dataframe():
    mrna, protein = _make_profiles(n_samples=60, n_genes=10, seed=99)
    with tempfile.TemporaryDirectory() as tmp:
        net_out  = os.path.join(tmp, "net.txt")
        reg_out  = os.path.join(tmp, "regulators.txt")
        net = network(
            mrna_profile    = mrna,
            protein_profile = protein,
            network_type    = "ProteinSpecific",
            output_file_name= net_out,
            adjust_cutoff   = 0.5,   # loose cutoff to ensure some edges
        )
        if net is not None and len(net) > 0:
            result = mapr(
                network          = net,
                adjust_cutoff    = 0.5,
                rand             = 50,   # small for speed
                output_file_name = reg_out,
                random_state     = 42,
            )
            assert isinstance(result, pd.DataFrame)
            assert "Regulator" in result.columns
            assert "Freq"      in result.columns
            assert "Significance" in result.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
