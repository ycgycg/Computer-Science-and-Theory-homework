import math

import torch

from vib.single_layer_vib import (
    InformationBottleneckLayer,
    VIBNet,
    get_mi_estimates,
)


class TestInformationBottleneckLayer:
    def test_forward_output_shapes(self):
        layer = InformationBottleneckLayer(input_dim=8, output_dim=4, beta=1e-3)
        x = torch.randn(5, 8)
        z, kld = layer(x)
        assert z.shape == (5, 4)
        assert kld.shape == (5,)

    def test_stores_hyperparameters(self):
        layer = InformationBottleneckLayer(input_dim=8, output_dim=4, beta=0.25)
        assert layer.input_dim == 8
        assert layer.output_dim == 4
        assert layer.beta == 0.25
        assert layer.fc_mu.in_features == 8
        assert layer.fc_mu.out_features == 4

    def test_kld_matches_closed_form(self):
        """With zero weights/bias mu=0, log_std=0 -> kld == 0 for every sample."""
        layer = InformationBottleneckLayer(input_dim=6, output_dim=3, beta=1.0)
        with torch.no_grad():
            for p in layer.parameters():
                p.zero_()
        z, kld = layer(torch.randn(7, 6))
        assert torch.allclose(kld, torch.zeros(7), atol=1e-6)

    def test_kld_is_nonnegative_typical(self):
        layer = InformationBottleneckLayer(input_dim=6, output_dim=3, beta=1.0)
        _, kld = layer(torch.randn(32, 6))
        # KLD to a standard normal prior is non-negative in expectation; the
        # analytic Gaussian KL used here is >= 0 elementwise.
        assert torch.all(kld >= -1e-5)

    def test_deterministic_mu_when_std_zero(self):
        """Driving log_std to -inf collapses sampling: z equals mu (=0 here)."""
        layer = InformationBottleneckLayer(input_dim=4, output_dim=2, beta=1.0)
        with torch.no_grad():
            layer.fc_mu.weight.zero_()
            layer.fc_mu.bias.zero_()
            layer.fc_log_std.weight.zero_()
            layer.fc_log_std.bias.fill_(-1000.0)
        z, _ = layer(torch.randn(3, 4))
        assert torch.allclose(z, torch.zeros(3, 2), atol=1e-6)


class TestVIBNet:
    def test_forward_shapes_flat_input(self):
        model = VIBNet(input_size=28 * 28, hidden_size=32, num_classes=10, beta=1e-3)
        x = torch.randn(4, 28 * 28)
        output, z, kld = model(x)
        assert output.shape == (4, 10)
        assert z.shape == (4, 16)  # hidden_size // 2
        assert kld.shape == (4,)

    def test_forward_flattens_image_input(self):
        model = VIBNet(input_size=28 * 28, hidden_size=32, num_classes=10, beta=1e-3)
        x = torch.randn(4, 1, 28, 28)
        output, z, kld = model(x)
        assert output.shape == (4, 10)
        assert z.shape == (4, 16)

    def test_backward_pass_populates_gradients(self):
        model = VIBNet(input_size=16, hidden_size=8, num_classes=3, beta=1e-2)
        x = torch.randn(6, 16)
        target = torch.randint(0, 3, (6,))
        output, _, kld = model(x)
        loss = torch.nn.functional.cross_entropy(output, target) + kld.mean()
        loss.backward()
        assert model.fc1.weight.grad is not None
        assert torch.any(model.fc1.weight.grad != 0)


class TestGetMiEstimates:
    def test_returns_finite_scalar_bit_estimates(self, image_loader, device):
        model = VIBNet(input_size=28 * 28, hidden_size=32, num_classes=10, beta=1e-3)
        i_xt, i_ty = get_mi_estimates(
            model, image_loader, device, subset_size=40, batch_size=8
        )
        assert math.isfinite(i_xt)
        assert math.isfinite(i_ty)
        assert i_ty >= 0.0

    def test_subset_size_is_clamped_to_dataset(self, image_loader, device):
        model = VIBNet(input_size=28 * 28, hidden_size=32, num_classes=10, beta=1e-3)
        # subset_size far exceeds the 40-sample dataset; must not raise.
        i_xt, i_ty = get_mi_estimates(
            model, image_loader, device, subset_size=10_000, batch_size=8
        )
        assert math.isfinite(i_xt)
        assert math.isfinite(i_ty)
