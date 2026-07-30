import math

import numpy as np
import torch

from vib.dnn_vib import (
    DNN_VIBNet,
    InformationBottleneckLayer,
    calculate_ib_curve,
    get_mi_estimates,
)


class TestInformationBottleneckLayer:
    def test_forward_output_shapes(self):
        layer = InformationBottleneckLayer(input_dim=8, output_dim=4)
        z, kld = layer(torch.randn(5, 8))
        assert z.shape == (5, 4)
        assert kld.shape == (5,)

    def test_log_std_is_clamped(self):
        """Huge fc_log_std output is clamped to <=2, keeping std finite."""
        layer = InformationBottleneckLayer(input_dim=4, output_dim=3)
        with torch.no_grad():
            layer.fc_log_std.weight.zero_()
            layer.fc_log_std.bias.fill_(1000.0)
        z, kld = layer(torch.randn(4, 4))
        assert torch.all(torch.isfinite(z))
        assert torch.all(torch.isfinite(kld))
        # std is bounded by exp(2); z stays within a few sigma with prob ~1.
        assert z.abs().max().item() < 1e3


class TestDnnVibNet:
    def test_num_layers_matches_dims(self):
        model = DNN_VIBNet(layer_dims=[16, 8, 4], num_classes=3)
        assert model.num_layers == 2
        assert len(model.ib_layers) == 2

    def test_forward_returns_per_layer_lists(self):
        model = DNN_VIBNet(layer_dims=[28 * 28, 32, 16], num_classes=10)
        output, z_list, kld_list = model(torch.randn(4, 1, 28, 28))
        assert output.shape == (4, 10)
        assert len(z_list) == 2
        assert len(kld_list) == 2
        assert z_list[0].shape == (4, 32)
        assert z_list[1].shape == (4, 16)
        assert all(k.shape == (4,) for k in kld_list)

    def test_backward_pass(self):
        model = DNN_VIBNet(layer_dims=[16, 8, 4], num_classes=3)
        output, _, kld_list = model(torch.randn(6, 16))
        target = torch.randint(0, 3, (6,))
        loss = torch.nn.functional.cross_entropy(output, target)
        loss = loss + sum(k.mean() for k in kld_list)
        loss.backward()
        assert model.classifier.weight.grad is not None


class TestGetMiEstimates:
    def test_returns_one_estimate_per_layer(self, image_loader, device):
        model = DNN_VIBNet(layer_dims=[28 * 28, 32, 16], num_classes=10)
        xt, ty = get_mi_estimates(
            model, image_loader, device, subset_size=40, batch_size=8
        )
        assert len(xt) == 2
        assert len(ty) == 2
        assert all(math.isfinite(v) for v in xt + ty)
        assert all(v >= 0.0 for v in ty)

    def test_subset_size_is_clamped_to_dataset(self, image_loader, device):
        model = DNN_VIBNet(layer_dims=[28 * 28, 32, 16], num_classes=10)
        xt, ty = get_mi_estimates(
            model, image_loader, device, subset_size=10_000, batch_size=8
        )
        assert len(xt) == 2
        assert all(math.isfinite(v) for v in xt + ty)


class TestCalculateIbCurve:
    def test_curve_length_and_monotonic_beta_sweep(self):
        rng = np.random.default_rng(0)
        y = np.arange(30) % 3
        X = rng.normal(size=(30, 5))
        ix, iy = calculate_ib_curve(
            X, y, num_clusters=8, beta_steps=6, epochs=3
        )
        assert len(ix) == 6
        assert len(iy) == 6
        assert all(np.isfinite(ix))
        assert all(np.isfinite(iy))

    def test_mutual_information_is_nonnegative(self):
        rng = np.random.default_rng(1)
        y = np.arange(24) % 2
        X = rng.normal(size=(24, 4))
        ix, iy = calculate_ib_curve(X, y, num_clusters=6, beta_steps=5, epochs=3)
        assert all(v >= -1e-6 for v in ix)
        assert all(v >= -1e-6 for v in iy)
