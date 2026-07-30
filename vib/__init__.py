"""Reusable Variational Information Bottleneck (VIB) components.

This package extracts the testable model classes and helper functions from the
project notebooks (``Untitled5.ipynb``, ``Untitled6.ipynb`` and
``Untitled7.ipynb``) so that they can be imported and unit tested independently
of the heavy MNIST training scripts that live at the bottom of those notebooks.

Modules
-------
single_layer_vib
    Single information-bottleneck layer network with a fixed ``beta`` (from
    ``Untitled5.ipynb``).
dnn_vib
    Deep network stacking several bottleneck layers with a fixed ``beta`` and a
    numpy Information-Bottleneck curve estimator (from ``Untitled6.ipynb``).
adaptive_vib
    Deep network with per-layer learnable ``log_betas`` and a refined IB curve
    estimator (from ``Untitled7.ipynb``).
"""

from . import adaptive_vib, dnn_vib, single_layer_vib

__all__ = ["single_layer_vib", "dnn_vib", "adaptive_vib"]
