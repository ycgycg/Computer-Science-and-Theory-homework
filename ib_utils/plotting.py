import matplotlib.pyplot as plt
import numpy as np

_XLABEL = "Compression: I(X; T) [bits]"
_YLABEL = "Prediction: I(T; Y) [bits]"


def plot_information_plane(mi_xt_history, mi_ty_history, epochs_for_mi,
                           title="Information Plane: Trajectory of Bottleneck Layer during Training"):
    """Information plane trajectory of a single bottleneck layer."""
    plt.figure(figsize=(10, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(epochs_for_mi)))

    scatter_plot = plt.scatter(mi_xt_history, mi_ty_history, c=colors, s=100, zorder=2)
    plt.plot(mi_xt_history, mi_ty_history, c="gray", linestyle="--",
             linewidth=1.5, zorder=1)

    for i, epoch in enumerate(epochs_for_mi):
        plt.text(mi_xt_history[i] * 1.01, mi_ty_history[i] * 1.01, f"E{epoch}",
                 fontsize=9)

    plt.title(title)
    plt.xlabel(_XLABEL)
    plt.ylabel(_YLABEL)
    plt.grid(True)
    cbar = plt.colorbar(scatter_plot, ticks=epochs_for_mi)
    cbar.set_label("Epoch")
    plt.show()


def plot_layer_information_plane(mi_history, epochs_for_mi, layer_dims,
                                 ib_curve=None, label_epochs=None,
                                 title="Information Plane: Layer Trajectories vs. Optimal Curve"):
    """Information plane trajectories of every layer, optionally with the IB curve.

    `mi_history` maps a layer index to {'xt': [...], 'ty': [...]}. `label_epochs`
    restricts which epochs get a text label (defaults to all of them).
    """
    num_layers = len(mi_history)
    fig, ax = plt.subplots(figsize=(14, 10))

    if ib_curve is not None:
        ax.plot(ib_curve[0], ib_curve[1], "k--", linewidth=2,
                label="IB Optimal Curve (Estimated)")

    colors = plt.cm.viridis(np.linspace(0, 1, num_layers))
    for i in range(num_layers):
        xt_vals = mi_history[i]["xt"]
        ty_vals = mi_history[i]["ty"]
        ax.plot(xt_vals, ty_vals, marker="o", markersize=5, linestyle="-",
                color=colors[i],
                label=f"Layer {i + 1} ({layer_dims[i]} -> {layer_dims[i + 1]})")
        for j, epoch in enumerate(epochs_for_mi):
            if label_epochs is not None and epoch not in label_epochs:
                continue
            ax.text(xt_vals[j] * 1.01, ty_vals[j] * 1.01, f"E{epoch}",
                    fontsize=8, color="black", ha="left", va="bottom")
        ax.scatter(xt_vals[-1], ty_vals[-1], color=colors[i], s=200,
                   edgecolors="black", marker="*", zorder=5)

    ax.set_title(title)
    ax.set_xlabel(_XLABEL)
    ax.set_ylabel(_YLABEL)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()
