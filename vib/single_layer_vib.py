"""Single-layer Variational Information Bottleneck network.

Extracted from ``Untitled5.ipynb``. The model applies a single stochastic
information-bottleneck layer between two fully connected layers.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_selection import mutual_info_classif
from torch.utils.data import DataLoader, Subset


class InformationBottleneckLayer(nn.Module):
    """A stochastic bottleneck layer using the reparameterization trick.

    ``forward`` returns the sampled representation ``z`` together with the
    per-sample KL divergence ``kld`` between the encoder distribution and a
    standard normal prior.
    """

    def __init__(self, input_dim, output_dim, beta):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.beta = beta
        self.fc_mu = nn.Linear(input_dim, output_dim)
        self.fc_log_std = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        mu = self.fc_mu(x)
        log_std = self.fc_log_std(x)
        std = torch.exp(log_std)
        eps = torch.randn_like(std)
        z = mu + eps * std
        kld = -0.5 * torch.sum(1 + 2 * log_std - mu.pow(2) - std.pow(2), dim=1)
        return z, kld


class VIBNet(nn.Module):
    """Fully connected classifier with a single bottleneck layer."""

    def __init__(self, input_size, hidden_size, num_classes, beta):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.ib_layer = InformationBottleneckLayer(hidden_size, hidden_size // 2, beta)
        self.fc2 = nn.Linear(hidden_size // 2, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        z, kld = self.ib_layer(x)
        output = self.fc2(z)
        return output, z, kld


def get_mi_estimates(model, dataloader, device, subset_size=1000, batch_size=100):
    """Estimate ``I(X;T)`` and ``I(T;Y)`` on a subset of ``dataloader``.

    ``I(X;T)`` is approximated by the mean KL divergence (converted to bits) and
    ``I(T;Y)`` by a k-NN mutual information estimator. Both are returned in bits.
    """
    model.eval()
    all_z = []
    all_y = []
    total_kld = 0.0

    subset_size = min(subset_size, len(dataloader.dataset))
    indices = np.random.choice(len(dataloader.dataset), subset_size, replace=False)
    subset = Subset(dataloader.dataset, indices)
    subset_loader = DataLoader(subset, batch_size=batch_size)

    with torch.no_grad():
        for data, target in subset_loader:
            data, target = data.to(device), target.to(device)
            _, z, kld = model(data)
            all_z.append(z.cpu().numpy())
            all_y.append(target.cpu().numpy())
            total_kld += kld.sum().item()

    all_z = np.concatenate(all_z, axis=0)
    all_y = np.concatenate(all_y, axis=0)

    i_xt = (total_kld / len(all_y)) / math.log(2)

    i_ty = mutual_info_classif(all_z, all_y, discrete_features=False).mean()
    i_ty = i_ty / math.log(2)

    return i_xt, i_ty
