import torch
import torch.nn as nn
import torch.nn.functional as F


class InformationBottleneckLayer(nn.Module):
    """Stochastic (variational) bottleneck layer returning a sample z and its KLD.

    `log_std_clamp` bounds log_std to keep exp(log_std) from overflowing or
    collapsing to zero; pass None to disable the clamp.
    """

    def __init__(self, input_dim, output_dim, log_std_clamp=(-10.0, 2.0)):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.log_std_clamp = log_std_clamp
        self.fc_mu = nn.Linear(input_dim, output_dim)
        self.fc_log_std = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        mu = self.fc_mu(x)
        log_std = self.fc_log_std(x)
        if self.log_std_clamp is not None:
            log_std = torch.clamp(log_std, *self.log_std_clamp)
        std = torch.exp(log_std)
        eps = torch.randn_like(std)
        z = mu + eps * std
        kld = -0.5 * torch.sum(1 + 2 * log_std - mu.pow(2) - std.pow(2), dim=1)
        return z, kld


class VIBNet(nn.Module):
    """Single-bottleneck classifier: fc -> relu -> bottleneck -> classifier."""

    def __init__(self, input_size, hidden_size, num_classes, beta,
                 log_std_clamp=None):
        super().__init__()
        self.beta = beta
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.ib_layer = InformationBottleneckLayer(
            hidden_size, hidden_size // 2, log_std_clamp=log_std_clamp
        )
        self.fc2 = nn.Linear(hidden_size // 2, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        z, kld = self.ib_layer(x)
        return self.fc2(z), z, kld


class DNN_VIBNet(nn.Module):
    """Stack of bottleneck layers followed by a linear classifier.

    When `R_target_per_layer` is given, a learnable per-layer log_beta
    parameter is created so the beta values can be optimised against the
    per-layer compression targets.
    """

    def __init__(self, layer_dims, num_classes, R_target_per_layer=None,
                 log_std_clamp=(-10.0, 2.0)):
        super().__init__()
        self.num_layers = len(layer_dims) - 1
        self.layer_dims = layer_dims
        self.R_target_per_layer = R_target_per_layer

        self.ib_layers = nn.ModuleList(
            InformationBottleneckLayer(
                layer_dims[i], layer_dims[i + 1], log_std_clamp=log_std_clamp
            )
            for i in range(self.num_layers)
        )

        if R_target_per_layer is not None:
            self.log_betas = nn.Parameter(torch.zeros(self.num_layers))

        self.classifier = nn.Linear(layer_dims[-1], num_classes)

    def weight_parameters(self):
        """Model parameters excluding the learnable betas."""
        return [p for name, p in self.named_parameters() if "log_betas" not in name]

    def forward(self, x):
        x = x.view(x.size(0), -1)

        z_list = []
        kld_list = []
        for i in range(self.num_layers):
            z, kld = self.ib_layers[i](x)
            z_list.append(z)
            kld_list.append(kld)
            x = F.relu(z) if i < self.num_layers - 1 else z

        return self.classifier(x), z_list, kld_list
