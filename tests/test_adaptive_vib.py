import math

import numpy as np
import torch

from vib.adaptive_vib import (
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


class TestAdaptiveDnnVibNet:
    def _model(self):
        r_target = torch.tensor([2.0, 1.5])
        return DNN_VIBNet(
            layer_dims=[28 * 28, 32, 16], num_classes=10, R_target_per_layer=r_target
        )

    def test_has_learnable_log_betas(self):
        model = self._model()
        assert isinstance(model.log_betas, torch.nn.Parameter)
        assert model.log_betas.shape == (2,)
        assert model.log_betas.requires_grad
        # initialised to zeros -> beta = exp(0) = 1
        assert torch.allclose(torch.exp(model.log_betas), torch.ones(2))

    def test_log_betas_registered_as_named_parameter(self):
        model = self._model()
        names = dict(model.named_parameters())
        assert "log_betas" in names

    def test_forward_shapes(self):
        model = self._model()
        output, z_list, kld_list = model(torch.randn(4, 1, 28, 28))
        assert output.shape == (4, 10)
        assert len(z_list) == 2
        assert len(kld_list) == 2

    def test_r_target_preserved(self):
        model = self._model()
        assert torch.allclose(model.R_target_per_layer, torch.tensor([2.0, 1.5]))

    def test_log_betas_receive_gradient(self):
        model = self._model()
        output, _, kld_list = model(torch.randn(5, 28 * 28))
        betas = torch.exp(model.log_betas)
        loss = sum(betas[i] * kld_list[i].mean() for i in range(model.num_layers))
        loss.backward()
        assert model.log_betas.grad is not None
        assert torch.any(model.log_betas.grad != 0)


class TestGetMiEstimates:
    def test_returns_one_estimate_per_layer(self, image_loader, device):
        model = DNN_VIBNet(
            layer_dims=[28 * 28, 32, 16],
            num_classes=10,
            R_target_per_layer=torch.tensor([2.0, 1.5]),
        )
        xt, ty = get_mi_estimates(
            model, image_loader, device, subset_size=40, batch_size=8
        )
        assert len(xt) == 2
        assert len(ty) == 2
        assert all(math.isfinite(v) for v in xt + ty)


class TestCalculateIbCurve:
    def test_curve_is_sorted_by_ixt(self):
        rng = np.random.default_rng(2)
        y = np.arange(30) % 3
        X = rng.normal(size=(30, 5))
        ix, iy = calculate_ib_curve(X, y, num_clusters=8, beta_steps=8, epochs=3)
        assert len(ix) == len(iy)
        # returned arrays are sorted ascending by I(X;T)
        assert np.all(np.diff(ix) >= -1e-9)

    def test_only_finite_nonnegative_points_kept(self):
        rng = np.random.default_rng(3)
        y = np.arange(24) % 2
        X = rng.normal(size=(24, 4))
        ix, iy = calculate_ib_curve(X, y, num_clusters=6, beta_steps=8, epochs=3)
        assert np.all(np.isfinite(ix))
        assert np.all(np.isfinite(iy))
        assert np.all(ix >= 0)
        assert np.all(iy >= 0)
