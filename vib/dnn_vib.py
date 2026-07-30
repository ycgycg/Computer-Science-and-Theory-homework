"""Deep VIB network with a fixed ``beta`` and an IB-curve estimator.

Extracted from ``Untitled6.ipynb``. Several stochastic bottleneck layers are
stacked; ``calculate_ib_curve`` estimates the theoretical Information
Bottleneck optimal curve via the classic iterative IB algorithm.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_selection import mutual_info_classif
from torch.utils.data import DataLoader, Subset


class InformationBottleneckLayer(nn.Module):
    """Stochastic bottleneck layer with ``log_std`` clamped for stability."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc_mu = nn.Linear(input_dim, output_dim)
        self.fc_log_std = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        mu = self.fc_mu(x)
        log_std = self.fc_log_std(x)
        log_std = torch.clamp(log_std, -10, 2)
        std = torch.exp(log_std)
        eps = torch.randn_like(std)
        z = mu + eps * std
        kld = -0.5 * torch.sum(1 + 2 * log_std - mu.pow(2) - std.pow(2), dim=1)
        return z, kld


class DNN_VIBNet(nn.Module):
    """Deep classifier stacking ``len(layer_dims) - 1`` bottleneck layers."""

    def __init__(self, layer_dims, num_classes):
        super().__init__()
        self.num_layers = len(layer_dims) - 1

        self.ib_layers = nn.ModuleList()
        for i in range(self.num_layers):
            self.ib_layers.append(
                InformationBottleneckLayer(layer_dims[i], layer_dims[i + 1])
            )

        self.classifier = nn.Linear(layer_dims[-1], num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)

        z_list = []
        kld_list = []

        for i in range(self.num_layers):
            z, kld = self.ib_layers[i](x)
            z_list.append(z)
            kld_list.append(kld)
            if i < self.num_layers - 1:
                x = F.relu(z)
            else:
                x = z

        output = self.classifier(x)

        return output, z_list, kld_list


def get_mi_estimates(model, dataloader, device, subset_size=2000, batch_size=128):
    """Estimate per-layer ``I(X;T)`` and ``I(T;Y)`` in bits.

    Returns two lists (one entry per bottleneck layer).
    """
    model.eval()
    num_layers = model.num_layers

    all_z = [[] for _ in range(num_layers)]
    all_y = []
    total_kld = np.zeros(num_layers)

    if subset_size > len(dataloader.dataset):
        subset_size = len(dataloader.dataset)
    indices = np.random.choice(len(dataloader.dataset), subset_size, replace=False)
    subset = Subset(dataloader.dataset, indices)
    subset_loader = DataLoader(subset, batch_size=batch_size)

    with torch.no_grad():
        for data, target in subset_loader:
            data, target = data.to(device), target.to(device)
            _, z_list, kld_list = model(data)

            all_y.append(target.cpu().numpy())
            for i in range(num_layers):
                all_z[i].append(z_list[i].cpu().numpy())
                total_kld[i] += kld_list[i].sum().item()

    all_y = np.concatenate(all_y, axis=0)
    for i in range(num_layers):
        all_z[i] = np.concatenate(all_z[i], axis=0)

    mi_xt_results = []
    mi_ty_results = []

    for i in range(num_layers):
        i_xt = (total_kld[i] / len(all_y)) / math.log(2)
        mi_xt_results.append(i_xt)

        i_ty = mutual_info_classif(all_z[i], all_y, discrete_features=False).mean()
        i_ty = i_ty / math.log(2)
        mi_ty_results.append(i_ty)

    return mi_xt_results, mi_ty_results


def calculate_ib_curve(X_feat, y_labels, num_clusters=50, beta_steps=20, epochs=10):
    """Estimate the IB optimal curve with the iterative IB algorithm.

    Returns ``(ix_curve, iy_curve)`` lists of ``I(X;T)`` / ``I(T;Y)`` values (in
    bits) computed for a geometric sweep of ``beta``.
    """
    N = X_feat.shape[0]
    num_classes = len(np.unique(y_labels))

    p_x = np.ones(N) / N
    p_y_given_x = np.eye(num_classes)[y_labels]

    p_t_given_x = np.random.rand(N, num_clusters)
    p_t_given_x /= p_t_given_x.sum(axis=1, keepdims=True)

    ix_curve, iy_curve = [], []
    betas = np.geomspace(1e-3, 100, num=beta_steps)

    for beta in betas:
        for _ in range(epochs):
            p_t = p_t_given_x.T @ p_x
            p_y_t = np.einsum("ij,ik,i->jk", p_y_given_x, p_t_given_x, p_x)
            p_y_given_t = p_y_t / (p_t + 1e-10)

            p_y_gx_reshaped = p_y_given_x[:, :, np.newaxis]
            p_y_gt_reshaped = p_y_given_t[np.newaxis, :, :]

            log_ratio = np.log(p_y_gx_reshaped + 1e-10) - np.log(p_y_gt_reshaped + 1e-10)
            kl_matrix = np.sum(p_y_gx_reshaped * log_ratio, axis=1)

            log_p_t_given_x = np.log(p_t[np.newaxis, :] + 1e-10) - beta * kl_matrix
            log_p_t_given_x -= np.max(log_p_t_given_x, axis=1, keepdims=True)

            p_t_given_x = np.exp(log_p_t_given_x)
            p_t_given_x /= p_t_given_x.sum(axis=1, keepdims=True) + 1e-10

        p_x_t = p_t_given_x * p_x[:, np.newaxis]
        i_xt = np.sum(
            p_x_t * np.log2((p_t_given_x + 1e-10) / (p_t[np.newaxis, :] + 1e-10))
        )

        p_y_t_joint = np.einsum("ij,ik->jk", p_y_given_x, p_x_t)
        p_y = np.sum(p_y_t_joint, axis=1)
        i_ty = np.sum(
            p_y_t_joint
            * np.log2(
                (p_y_t_joint + 1e-10)
                / (p_y[:, np.newaxis] * p_t[np.newaxis, :] + 1e-10)
            )
        )

        ix_curve.append(i_xt)
        iy_curve.append(i_ty)

    return ix_curve, iy_curve
