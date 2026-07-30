import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_mnist_loaders(batch_size, root="./data"):
    """Return (train_loader, test_loader, train_dataset, test_dataset) for MNIST."""
    train_dataset = datasets.MNIST(
        root=root, train=True, transform=transforms.ToTensor(), download=True
    )
    test_dataset = datasets.MNIST(
        root=root, train=False, transform=transforms.ToTensor()
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, train_dataset, test_dataset


def random_subset_loader(dataset, subset_size, batch_size):
    """DataLoader over a random subset of `dataset`, capped at its length."""
    subset_size = min(subset_size, len(dataset))
    indices = np.random.choice(len(dataset), subset_size, replace=False)
    return DataLoader(Subset(dataset, indices), batch_size=batch_size)


def get_feature_batch(model, dataset, device, subset_size=1000):
    """Deterministic first-bottleneck features (relu(mu)) for a random subset.

    Used as the input to `calculate_ib_curve`; returns (features, labels) as
    numpy arrays.
    """
    loader = random_subset_loader(dataset, subset_size, batch_size=subset_size)
    model.eval()
    with torch.no_grad():
        data, targets = next(iter(loader))
        x = data.to(device).view(data.size(0), -1)
        features = F.relu(model.ib_layers[0].fc_mu(x))
    return features.cpu().numpy(), targets.numpy()
