import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


@pytest.fixture(autouse=True)
def _seed():
    """Make every test deterministic."""
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def image_loader():
    """A tiny MNIST-shaped dataloader: 40 samples of 1x28x28 images, 10 classes."""
    n, num_classes = 40, 10
    images = torch.randn(n, 1, 28, 28)
    labels = torch.arange(n) % num_classes
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=8, shuffle=False)


@pytest.fixture
def flat_loader():
    """A tiny dataloader of already-flattened feature vectors."""
    n, dim, num_classes = 40, 16, 10
    feats = torch.randn(n, dim)
    labels = torch.arange(n) % num_classes
    dataset = TensorDataset(feats, labels)
    return DataLoader(dataset, batch_size=8, shuffle=False)
