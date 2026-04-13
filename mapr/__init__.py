"""
MaPR — Master regulators of Protein abundance (Python implementation).

This package provides two main functions:

- :func:`~mapr.network.network` — construct a post-transcriptional regulatory
  network by simultaneously analysing transcriptomic and proteomic data.

- :func:`~mapr.mapr.mapr` — identify master protein abundance regulators via
  permutation testing on the regulatory network.

Example
-------
>>> import pandas as pd
>>> from mapr import network, mapr
>>>
>>> # mrna_profile / protein_profile: genes × samples DataFrames
>>> net = network(mrna_profile, protein_profile, network_type="ProteinSpecific")
>>> regulators = mapr(net, rand=1000)
"""

from .network import network
from .mapr import mapr

__all__ = ["network", "mapr"]
__version__ = "1.0.0"
__author__ = "Zishan Wang, Kuan-lin Huang"
