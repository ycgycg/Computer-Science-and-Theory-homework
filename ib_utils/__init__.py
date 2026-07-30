"""Shared utilities for the variational information bottleneck notebooks."""

from .data import get_device, get_mnist_loaders, get_feature_batch
from .layers import DNN_VIBNet, InformationBottleneckLayer, VIBNet
from .mi import calculate_ib_curve, get_mi_estimates, get_mi_estimates_per_layer
from .plotting import plot_information_plane, plot_layer_information_plane
from .training import evaluate

__all__ = [
    "DNN_VIBNet",
    "InformationBottleneckLayer",
    "VIBNet",
    "calculate_ib_curve",
    "evaluate",
    "get_device",
    "get_feature_batch",
    "get_mi_estimates",
    "get_mi_estimates_per_layer",
    "get_mnist_loaders",
    "plot_information_plane",
    "plot_layer_information_plane",
]
