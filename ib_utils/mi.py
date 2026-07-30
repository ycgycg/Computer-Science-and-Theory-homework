import math

import numpy as np
import torch
from sklearn.feature_selection import mutual_info_classif

from .data import random_subset_loader

EPS = 1e-10


def _bits(nats):
    return nats / math.log(2)


def get_mi_estimates_per_layer(model, dataloader, device, batch_size,
                               subset_size=2000, verbose=True):
    """Estimate I(X;T_i) and I(T_i;Y) in bits for every bottleneck layer.

    I(X;T) is approximated by the mean KLD of the layer, I(T;Y) by the k-NN
    estimator of `mutual_info_classif`.
    """
    model.eval()
    num_layers = model.num_layers

    all_z = [[] for _ in range(num_layers)]
    all_y = []
    total_kld = np.zeros(num_layers)

    subset_loader = random_subset_loader(dataloader.dataset, subset_size, batch_size)
    with torch.no_grad():
        for data, target in subset_loader:
            data, target = data.to(device), target.to(device)
            _, z_list, kld_list = model(data)
            all_y.append(target.cpu().numpy())
            for i in range(num_layers):
                all_z[i].append(z_list[i].cpu().numpy())
                total_kld[i] += kld_list[i].sum().item()

    all_y = np.concatenate(all_y, axis=0)
    mi_xt_results = []
    mi_ty_results = []
    for i in range(num_layers):
        z = np.concatenate(all_z[i], axis=0)
        i_xt = _bits(total_kld[i] / len(all_y))
        i_ty = _bits(mutual_info_classif(z, all_y, discrete_features=False).mean())
        mi_xt_results.append(i_xt)
        mi_ty_results.append(i_ty)
        if verbose:
            print(f"  Layer {i + 1}: I(X,T)={i_xt:.3f} bits, I(T,Y)={i_ty:.3f} bits")

    return mi_xt_results, mi_ty_results


def get_mi_estimates(model, dataloader, device, batch_size, subset_size=1000):
    """Single-bottleneck variant of `get_mi_estimates_per_layer`."""
    model.eval()
    all_z = []
    all_y = []
    total_kld = 0.0

    subset_loader = random_subset_loader(dataloader.dataset, subset_size, batch_size)
    with torch.no_grad():
        for data, target in subset_loader:
            data, target = data.to(device), target.to(device)
            _, z, kld = model(data)
            all_z.append(z.cpu().numpy())
            all_y.append(target.cpu().numpy())
            total_kld += kld.sum().item()

    all_z = np.concatenate(all_z, axis=0)
    all_y = np.concatenate(all_y, axis=0)

    i_xt = _bits(total_kld / len(all_y))
    i_ty = _bits(mutual_info_classif(all_z, all_y, discrete_features=False).mean())
    return i_xt, i_ty


def calculate_ib_curve(X_feat, y_labels, num_clusters=50, beta_steps=20, epochs=10,
                       beta_range=(1e-3, 100.0), verbose=True):
    """Estimate the optimal IB curve with the iterative Blahut-Arimoto style updates.

    Returns (ix_curve, iy_curve) in bits, sorted by increasing I(X;T).
    """
    if verbose:
        print("\n--- Estimating the Information Bottleneck Optimal Curve ---")
        print("This may take a few minutes...")

    N = X_feat.shape[0]
    num_classes = len(np.unique(y_labels))

    p_x = np.ones(N) / N
    p_y_given_x = np.eye(num_classes)[y_labels]

    p_t_given_x = np.random.rand(N, num_clusters)
    p_t_given_x /= p_t_given_x.sum(axis=1, keepdims=True)

    ix_curve, iy_curve = [], []
    for beta in np.geomspace(beta_range[0], beta_range[1], num=beta_steps):
        for _ in range(epochs):
            p_t = p_t_given_x.T @ p_x
            p_y_t = np.einsum("ij,ik,i->jk", p_y_given_x, p_t_given_x, p_x)
            p_y_given_t = p_y_t / (p_t + EPS)[np.newaxis, :]

            log_ratio = (
                np.log(p_y_given_x[:, :, np.newaxis] + EPS)
                - np.log(p_y_given_t[np.newaxis, :, :] + EPS)
            )
            kl_matrix = np.sum(p_y_given_x[:, :, np.newaxis] * log_ratio, axis=1)

            log_p_t_given_x = np.log(p_t[np.newaxis, :] + EPS) - beta * kl_matrix
            log_p_t_given_x -= np.max(log_p_t_given_x, axis=1, keepdims=True)
            p_t_given_x = np.exp(log_p_t_given_x)
            p_t_given_x /= p_t_given_x.sum(axis=1, keepdims=True) + EPS

        p_t = p_t_given_x.T @ p_x
        p_x_t = p_t_given_x * p_x[:, np.newaxis]
        i_xt = np.sum(
            p_x_t * np.log2((p_t_given_x + EPS) / (p_t[np.newaxis, :] + EPS))
        )

        p_y_t_joint = np.einsum("ij,ik->jk", p_y_given_x, p_x_t)
        p_y = np.sum(p_y_t_joint, axis=1)
        i_ty = np.sum(
            p_y_t_joint
            * np.log2(
                (p_y_t_joint + EPS)
                / (p_y[:, np.newaxis] * p_t[np.newaxis, :] + EPS)
            )
        )

        if np.isnan(i_xt) or np.isnan(i_ty) or i_xt < 0 or i_ty < 0:
            continue
        ix_curve.append(i_xt)
        iy_curve.append(i_ty)
        if verbose:
            print(f"Beta: {beta:.3f}, I(X,T): {i_xt:.3f}, I(T,Y): {i_ty:.3f}")

    order = np.argsort(ix_curve)
    if verbose:
        print("--- IB Curve estimation finished. ---")
    return np.array(ix_curve)[order], np.array(iy_curve)[order]
